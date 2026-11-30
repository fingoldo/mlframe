"""Nearest-past-value ("as-of") join: match each row to its most recent historical analog by group keys.

A common feature-engineering need is "what was this entity's most recent known value of feature X as of this
row's timestamp" -- naively implemented via a per-row/per-group lookup loop, this is O(n^2) or worse. Both
polars and pandas provide a native as-of join (``join_asof``/``merge_asof``) that does this in a single
sorted-merge pass; this module is a thin, dataframe-agnostic wrapper so callers don't have to special-case
polars vs pandas call conventions, and defaults to the faster polars path when the library is available.
"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd


def _nearest_past_join_single_tier(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    on: str,
    by_list: List[str],
    right_value_cols: List[str],
    suffix: str,
) -> pd.DataFrame:
    """One backward as-of match at a single fixed key schema; body of the original single-key implementation."""
    try:
        import polars as pl

        left_pl = pl.from_pandas(left_df[[on, *by_list]].reset_index(drop=True)).with_row_index("_row_idx")
        right_pl = pl.from_pandas(right_df[[on, *by_list, *right_value_cols]].reset_index(drop=True))
        # a common source of `on` being int in one frame and float in the other (e.g. left is a computed
        # query timestamp, right is raw integer periods) -- join_asof requires identical key dtypes.
        if left_pl.schema[on] != right_pl.schema[on]:
            left_pl = left_pl.with_columns(pl.col(on).cast(pl.Float64))
            right_pl = right_pl.with_columns(pl.col(on).cast(pl.Float64))

        left_sorted = left_pl.sort(on)
        right_sorted = right_pl.sort(on)
        # both frames are sorted globally by ``on`` above, which implies per-``by``-group sortedness (a
        # subsequence of a sorted sequence is sorted) -- polars can't verify that cheaply itself when ``by``
        # groups are present and warns regardless; check_sortedness=False silences the false-positive warning.
        joined = left_sorted.join_asof(right_sorted, on=on, by=by_list or None, strategy="backward", check_sortedness=False)
        joined = joined.sort("_row_idx").drop("_row_idx")
        result_pd = joined.to_pandas()

        out = left_df.reset_index(drop=True).copy()
        for col in right_value_cols:
            new_name = f"{col}{suffix}" if col in out.columns else col
            out[new_name] = result_pd[col].to_numpy()
        return out
    except ImportError:
        # Row position is carried in a private column, not reset_index(): that column is literally named "index", which collided with a
        # user column of that name or with a named index (audit 24-F58). The original index is restored from left_df at the end.
        row_col = "__nearest_past_row__"
        left_sorted = left_df.reset_index(drop=True)
        left_sorted[row_col] = np.arange(len(left_sorted))
        left_sorted = left_sorted.sort_values(on, kind="stable")
        right_sorted = right_df[[on, *by_list, *right_value_cols]].sort_values(on, kind="stable")
        merged = pd.merge_asof(left_sorted, right_sorted, on=on, by=by_list or None, direction="backward", suffixes=("", suffix))
        merged = merged.sort_values(row_col, kind="stable").drop(columns=row_col)
        merged.index = left_df.index
        return merged


def _historical_group_sizes(left_rows: pd.DataFrame, right_df: pd.DataFrame, on: str, tier_by_list: Sequence[str]) -> np.ndarray:
    """Per left row, how many right rows of its ``by`` group are HISTORICAL (``right[on] <= left[on]``). Counting the whole group also counted rows from
    after the left row, so a group with one past row and nine future ones passed the sparsity floor and the feature depended on data from its own future."""
    n = len(left_rows)
    if not tier_by_list:
        return np.asarray(np.searchsorted(np.sort(right_df[on].to_numpy()), left_rows[on].to_numpy(), side="right"), dtype=np.int64)
    right_times = {k if isinstance(k, tuple) else (k,): np.sort(g[on].to_numpy()) for k, g in right_df.groupby(list(tier_by_list))}
    left_on = left_rows[on].to_numpy()
    sizes = np.zeros(n, dtype=np.int64)
    for key, positions in left_rows.reset_index(drop=True).groupby(list(tier_by_list)).indices.items():
        times = right_times.get(key if isinstance(key, tuple) else (key,))
        if times is not None:
            sizes[positions] = np.searchsorted(times, left_on[positions], side="right")
    return sizes


def nearest_past_join(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    on: str,
    by: Optional[Sequence[str]] = None,
    right_value_cols: Optional[Sequence[str]] = None,
    suffix: str = "_asof",
    fallback_by_chain: Optional[Sequence[Optional[Sequence[str]]]] = None,
    min_group_size: int = 1,
    tier_col: Optional[str] = None,
) -> pd.DataFrame:
    """Attach each ``left_df`` row's nearest-past ``right_df`` row's value columns, matched by ``by`` keys.

    Parameters
    ----------
    left_df
        Rows to enrich; must contain ``on`` and every column in ``by`` (and in every ``fallback_by_chain`` tier).
    right_df
        Historical rows to match against; must contain ``on`` and every column in ``by``.
    on
        The ordering column (e.g. a timestamp/period id) both frames are matched on -- for each ``left_df``
        row, the LATEST ``right_df`` row within the same ``by`` group with ``right_df[on] <= left_df[on]`` is
        selected (backward as-of match; no future leakage).
    by
        Grouping key columns (e.g. entity id) that must match exactly; ``None`` matches across the whole
        frame with no grouping. This is the first (finest) tier when ``fallback_by_chain`` is given.
    right_value_cols
        Columns from ``right_df`` to attach; defaults to every column in ``right_df`` other than ``on``/``by``.
    suffix
        Appended to attached column names that collide with an existing ``left_df`` column.
    fallback_by_chain
        Opt-in multi-key fallback chain (default ``None`` -- disabled, single fixed-key behavior, output
        bit-identical to omitting this param). When given, each element is a coarser ``by``-key schema
        (``None`` or ``[]`` for a global, keyless nearest-past match) tried in order for rows that remain
        unmatched -- or matched against a group with fewer than ``min_group_size`` historical rows ("too
        sparse") -- after the previous tier. A typical chain narrows a fine key (e.g. time-of-day+weekday)
        down to a coarser one (time-of-day only) and finally to no key at all, so every row gets the best
        available analog instead of ``NaN`` whenever the finest key happens to be too sparse for it.
    min_group_size
        Minimum number of historical ``right_df`` rows in a row's ``by``-key group (of the tier actually
        used) for a tier's match to be accepted as non-sparse; only consulted when ``fallback_by_chain`` is
        given. Groups smaller than this are treated as unmatched at that tier even if a nearest-past value
        was found, and the row falls through to the next, coarser tier.
    tier_col
        If given (only meaningful together with ``fallback_by_chain``), the name of an added integer column
        recording which tier matched each row: 0 for ``by`` itself, 1.. for ``fallback_by_chain`` entries in
        order, -1 if no tier produced a match at all. Each ``right_value_cols`` entry is retried independently
        per row across tiers (one column matching at a fine tier does not stop a still-null sibling column
        from being retried at a coarser one), so this records the LAST (coarsest) tier that resolved ANY of
        that row's columns, not necessarily every column's own tier.

    Returns
    -------
    pd.DataFrame
        ``left_df`` with the matched ``right_df`` value columns appended (``NaN`` where no eligible past row
        exists for that group, across every tier tried).
    """
    by_list = list(by) if by else []
    if right_value_cols is None:
        right_value_cols = [c for c in right_df.columns if c != on and c not in by_list]
    right_value_cols = list(right_value_cols)

    if fallback_by_chain is None:
        return _nearest_past_join_single_tier(left_df, right_df, on, by_list, right_value_cols, suffix)

    tiers: List[List[str]] = [by_list] + [list(tier) if tier else [] for tier in fallback_by_chain]

    # A fallback tier's key columns must not overlap right_value_cols (resolved once, from by, above) --
    # a tier introducing a key column that's also a value column would build a duplicate-column frame in
    # _nearest_past_join_single_tier and raise a confusing pandas error deep in the tier loop instead of
    # a clear one here.
    value_cols_set = set(right_value_cols)
    for tier_idx, tier_by_list in enumerate(tiers):
        overlap = value_cols_set.intersection(tier_by_list)
        if overlap:
            raise ValueError(
                f"nearest_past_join: fallback tier {tier_idx} 'by' columns {sorted(overlap)} overlap "
                f"right_value_cols; a key column cannot also be a value column."
            )

    # ``out`` is positional (RangeIndex). Index the source rows with the same labels so the tier loop never
    # mixes the caller's original index with ``out``'s (audit 24-F13).
    left_df_r = left_df.reset_index(drop=True)
    out = left_df_r.copy()
    attached_names = [f"{col}{suffix}" if col in out.columns else col for col in right_value_cols]
    for new_name, src_col in zip(attached_names, right_value_cols):
        # NaN in a numeric column, not `pd.NA` in an object one. Seeding with pd.NA gave every attached column
        # object dtype holding a mix of pd.NA and Python floats, so `np.isnan` raised, `.to_numpy(np.float64)`
        # and polars conversion either raised or silently coerced, and the dtype changed purely by enabling the
        # fallback chain -- the single-tier `merge_asof` path returns proper float columns for the same inputs.
        src_dtype = right_df[src_col].dtype
        if pd.api.types.is_float_dtype(src_dtype):
            seed_dtype: Any = src_dtype
        elif pd.api.types.is_numeric_dtype(src_dtype) and not isinstance(src_dtype, pd.api.extensions.ExtensionDtype):
            seed_dtype = np.float64  # plain int/bool columns become float64 with NaN, exactly as the single-tier merge_asof path does
        else:
            # string / category / datetime / object / nullable sources keep their dtype with all-NA values; a float64 seed raised or was coerced
            # (FutureWarning on assignment) the moment a non-numeric match was written into it (audit 05-F16).
            seed_dtype = src_dtype
        out[new_name] = pd.Series(np.nan, index=out.index, dtype=seed_dtype)
    matched_tier = pd.Series(-1, index=out.index, dtype="int64")
    # Per-(row, column) outstanding mask -- a row must keep retrying at coarser tiers for whichever of its
    # OWN attached columns are still null, not get dropped from retry entirely the moment ANY ONE column
    # matches (the matched right-row can be non-null in one right_value_col and null in another).
    still_needed = pd.DataFrame(True, index=out.index, columns=attached_names)

    for tier_idx, tier_by_list in enumerate(tiers):
        unresolved = still_needed.any(axis=1)
        if not unresolved.any():
            break
        unresolved_idx = out.index[unresolved.to_numpy()]
        candidate = _nearest_past_join_single_tier(left_df_r.loc[unresolved_idx].reset_index(drop=True), right_df, on, tier_by_list, right_value_cols, suffix)
        candidate.index = unresolved_idx

        # a group with fewer than ``min_group_size`` historical rows counts as "too sparse" even when a
        # nearest-past value technically exists, so its rows still fall through to the next, coarser tier.
        # vectorized via merge (not a per-row dict/tuple lookup, which dominates wall time on large inputs).
        row_group_sizes = _historical_group_sizes(left_df_r.loc[unresolved_idx], right_df, on, tier_by_list)

        sparse = row_group_sizes < min_group_size
        for new_name in attached_names:
            needed_here = still_needed.loc[candidate.index, new_name].to_numpy()
            col_resolved = candidate[new_name].notna().to_numpy() & ~sparse & needed_here
            resolved_idx = candidate.index[col_resolved]
            out.loc[resolved_idx, new_name] = candidate.loc[resolved_idx, new_name].to_numpy()
            still_needed.loc[resolved_idx, new_name] = False
            matched_tier.loc[resolved_idx] = tier_idx

    if tier_col is not None:
        out[tier_col] = matched_tier.to_numpy()
    return out


__all__ = ["nearest_past_join"]
