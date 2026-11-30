"""Bulk statement-to-statement diff features for panel/longitudinal entity data.

Computing ``value_t - value_{t-1}`` per entity for a handful of hand-picked columns is a routine step -- but
a 3rd-place AmEx-default-prediction team found systematically diffing EVERY numeric column per customer (2604
diff features, the single largest and most impactful feature block, called out as "the magic") beat manual
cherry-picking. This is a thin, bulk-multi-column wrapper around the existing boundary-safe
``per_group_shift`` (never leaks a diff across entities), generalizing the pattern to an arbitrary column list
in one call rather than requiring a hand-written diff per column.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from mlframe.feature_engineering.grouped import per_group_shift_source_index


def entity_diff_features(
    df: pd.DataFrame,
    entity_col: str,
    feature_cols: Optional[Sequence[str]] = None,
    n: int = 1,
    suffix: str = "_diff",
    lags: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """Compute ``value_t - value_{t-n}`` per entity for every column in ``feature_cols``, in one call.

    Parameters
    ----------
    df
        Panel/longitudinal frame, already sorted chronologically WITHIN each entity (row order defines the
        "statement sequence"; this function does not re-sort).
    entity_col
        Grouping key.
    feature_cols
        Numeric columns to diff; defaults to every numeric column other than ``entity_col``.
    n
        Lag distance for the diff (``1`` = statement-to-statement, ``2`` for a coarser diff, etc.). Ignored
        when ``lags`` is given.
    suffix
        Appended to each source column name for its diff column.
    lags
        Opt-in multi-lag mode: a list of lag distances (e.g. ``[1, 2, 5]``). When given, ``n`` is ignored and
        one ``{col}{suffix}_lag{lag}`` column is emitted per (column, lag) pair instead of the single
        ``{col}{suffix}`` column -- a single-step diff smooths a slow multi-row regime shift into near-zero
        deltas each step, while a longer lag exposes it directly. ``None`` (the default) preserves the
        original single-lag behavior bit-for-bit.

    Returns
    -------
    pd.DataFrame
        ``df`` with new diff columns (``NaN`` for an entity's first ``n``/``lag`` rows, per
        ``per_group_shift``'s boundary-safe contract -- never bleeds across entities).
    """
    if feature_cols is None:
        feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != entity_col]
    feature_cols = list(feature_cols)

    # Shallow copy: the loop below only ever appends new columns (out[col_name] = ...), never
    # mutates an existing column in place, so a deep copy of a potentially large panel frame is
    # unnecessary -- matches the established convention elsewhere in this package (e.g.
    # sentinel_missing_count.py, categorical_group_concat.py).
    out = df.copy(deep=False)
    group_ids = df[entity_col].to_numpy()
    lag_list = list(n_ for n_ in (lags if lags is not None else [n]))
    diffs: dict[str, np.ndarray] = {}
    # Group segmentation once per lag, shared by every column (it was redone per (column, lag): thousands of identical sorts; audit 05-F23).
    lag_src = {lag: per_group_shift_source_index(group_ids, n=lag) for lag in dict.fromkeys(lag_list)}
    for col in feature_cols:
        values = df[col].to_numpy(dtype=np.float64)
        for lag in lag_list:
            src = lag_src[lag]
            lagged = np.where(src >= 0, values[np.maximum(src, 0)], np.nan)
            col_name = f"{col}{suffix}" if lags is None else f"{col}{suffix}_lag{lag}"
            diffs[col_name] = values - lagged

    # One concat instead of one insert per column: ~2600 inserts into an already wide frame fragmented it and raised pandas' PerformanceWarning (23-F7).
    # A diff that reuses an existing column's name replaces it in place, as the per-column assignment did.
    for name in [c for c in diffs if c in out.columns]:
        out[name] = diffs.pop(name)
    if diffs:
        out = pd.concat([out, pd.DataFrame(diffs, index=df.index)], axis=1)

    return out


__all__ = ["entity_diff_features"]
