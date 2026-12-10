"""Grouped multi-stat aggregator with CMI gate (Layer 87, 2026-06-01).

The single most-critical FE family in tabular ML competitions (NVIDIA cuDF
Kaggle Grandmaster blog, technique #1): for a categorical / low-cardinality
*group* key and a continuous *numeric* column, compute a per-group statistic
(mean / std / min / max / nunique / skew / median) and broadcast it back to
every row in the group. Two derived "anomaly-from-norm" residuals are also
emitted per (group, num) pair:

* ``z-within-group``   ``(x - mean(x | group)) / std(x | group)`` - how many
  group-local standard deviations a row sits from its group centre.
* ``ratio-to-group``   ``x / mean(x | group)`` - multiplicative deviation.

Why this matters
----------------

A raw column ``x`` can carry near-zero marginal MI about ``y`` while the
*group-conditioned* statistic of ``x`` is the real signal. Example: customer
spend ``x`` is noisy, but ``mean(spend | region)`` (the region's typical
spend) drives ``y``. Broadcasting the per-group mean recovers the signal that
raw ``x`` hides.

The CMI gate (reusing the Layer 60 conditional-MI primitives in
``_mi_greedy_cmi_fe``) ranks each engineered aggregate by ``CMI(agg; y |
base_cols)`` - i.e. the NEW information the aggregate adds on top of the
already-present raw columns. An aggregate that merely re-expresses a raw
column already in the support (e.g. a group-mean that just shifts ``x`` when
the group is degenerate) scores near zero CMI and is gated out. The gate
additionally requires the aggregate's CMI to exceed the source num_col's own
marginal MI by a margin (uplift), so redundant broadcasts are dropped.

Recipe-based replay
-------------------

Each surviving aggregate is stored as a ``grouped_agg`` recipe carrying
``{group_col, num_col, stat, group_lookup_dict, global_value}`` (plus the
mean/std lookups needed by the two residual variants). Replay reads ONLY X:
each test row maps its group key through the stored lookup; unseen groups
fall back to the global statistic computed at fit. No y reference is captured
at fit time, so ``transform`` is leakage-free by construction.
"""
from __future__ import annotations

from ._grouped_coerce_shared import auto_detect_group_cols, coerce_X_for_grouped, auto_detect_num_cols_skip_grp as _auto_detect_num_cols

import logging
from typing import Any, Optional, Sequence

import numpy as np
from ._agg_stat_helpers import agg_func_for_stat
from ._fe_usability_signal import _crit_np_dtype
import pandas as pd

from ._internals import canonical_group_token, group_key_strings
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
from mlframe.utils.array_shape import length_of
from mlframe.utils.log_throttle import log_throttle
if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

__all__ = [
    "STAT_NAMES",
    "engineered_name_grouped_agg",
    "engineered_name_grouped_z",
    "engineered_name_grouped_ratio",
    "generate_grouped_agg_features",
    "grouped_agg_with_recipes",
    "score_grouped_agg_by_cmi_uplift",
    "hybrid_grouped_agg_fe",
]

STAT_NAMES = ("mean", "std", "min", "max", "nunique", "skew", "median")

# Stats whose per-group lookup also doubles as the residual base (mean/std).
_RESIDUAL_STATS = ("mean", "std")

def engineered_name_grouped_agg(num_col: str, group_col: str, stat: str) -> str:
    """Canonical engineered-column name for a per-group aggregate (e.g. group mean/std), parseable back by the recipe replay path."""
    return f"grpagg_{stat}({num_col}|{group_col})"

def engineered_name_grouped_z(num_col: str, group_col: str) -> str:
    """Canonical engineered-column name for the within-group z-score (``(x - group_mean) / group_std``)."""
    return f"grpz({num_col}|{group_col})"

def engineered_name_grouped_ratio(num_col: str, group_col: str) -> str:
    """Canonical engineered-column name for the value-to-group-mean ratio."""
    return f"grpratio({num_col}|{group_col})"

# ---------------------------------------------------------------------------
# Per-group statistic computation
# ---------------------------------------------------------------------------

def _global_value_for_stat(x: np.ndarray, stat: str) -> float:
    """Global fallback statistic for unseen groups at replay time."""
    from ._agg_stat_helpers import global_value_for_stat

    return global_value_for_stat(stat, x, "grouped_agg")

def _broadcast_lookup(
    group_keys: np.ndarray, lookup: dict, global_value: float, dtype: Any = None,
) -> np.ndarray:
    """Map each row's group key through ``lookup`` (str-keyed), unseen ->
    global. Result NaN-scrubbed to ``global_value`` then to 0 as last resort.

    Group columns are low-cardinality, so the ``str(key)`` + ``dict.get`` is
    resolved once per UNIQUE key and broadcast back via the inverse index
    rather than once per row. On n=40k with ~8 groups this turns ~40k Python
    str()/get calls into ~8 (the per-row listcomp dominated the Layer 87
    grouped-agg profile: 2.9s tottime / 144 calls). Bit-identical to the
    per-row mapping (same str()+get per distinct key, deduplicated).
    """
    from ._grouped_coerce_shared import broadcast_lookup

    return broadcast_lookup(group_keys, lookup, global_value, dtype)

def _batched_group_moments(X: pd.DataFrame, g: Any, cur_num_cols: Sequence[str]) -> "tuple | None":
    """``(means, stds, group values)`` of all ``cur_num_cols`` by one batched call (kernel-tuned host or device), or ``None`` when there is no column or the batch failed (the per-column groupby then answers)."""
    batch_moments = None
    if cur_num_cols:
        try:
            from ._grouped_agg_moments_ktc import grouped_moments_auto

            _codes, _uniques = pd.factorize(g, sort=False)
            _m, _s = grouped_moments_auto(np.column_stack([np.asarray(X[c].to_numpy(), dtype=np.float64) for c in cur_num_cols]), np.asarray(_codes, dtype=np.int64))  # Intentional float64: group statistics
            if _m.shape[0] == len(_uniques):
                batch_moments = (_m, _s, _uniques)
        except Exception as exc:  # best-effort: the batch is an accelerator, the groupby answer stands (same values)
            log_throttle(logger, "grouped_agg_batch_moments", logging.DEBUG, "batched moments failed (%s: %s); the groupby answer stands", type(exc).__name__, exc)
            batch_moments = None
    return batch_moments


@fe_timed("grouped_agg")
def generate_grouped_agg_features(
    X: pd.DataFrame,
    group_cols: Sequence[str],
    num_cols: Sequence[str],
    stats: Sequence[str] = STAT_NAMES,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Compute per-(group_col, num_col, stat) broadcasts plus the z-within-group
    and ratio-to-group residuals.

    Returns ``(enc_df, raw_recipes)`` where ``raw_recipes[name]`` is the
    kwargs dict for :func:`engineered_recipes.build_grouped_agg_recipe`.

    The per-group stat lookup table (str-keyed group value -> statistic) is
    stored in each recipe so :func:`apply` reads only X at replay. Unseen
    groups fall back to the fit-time global statistic.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"generate_grouped_agg_features: X must be a pandas DataFrame; " f"got {type(X).__name__}")
    group_cols = [c for c in group_cols if c in X.columns]
    stats = [s for s in stats if s in STAT_NAMES]
    encoded: dict[str, np.ndarray] = {}
    raw_recipes: dict[str, dict] = {}
    if not group_cols or not stats:
        return pd.DataFrame(index=X.index), raw_recipes

    for group_col in group_cols:
        g = X[group_col]
        g_keys = group_key_strings(g)
        # The grouper (hash/factorize of group_col) doesn't depend on num_col; build it once per
        # group_col and slice a fresh Series-groupby off it per num_col instead of re-factorizing.
        gb = X.groupby(group_col, observed=True, sort=False)
        cur_num_cols = [c for c in num_cols if c in X.columns and c != group_col and pd.api.types.is_numeric_dtype(X[c])]
        # the group means and stds of all the numeric columns in one batched call (kernel-tuned host/device); a failure keeps the per-column groupby below
        batch_moments = _batched_group_moments(X, g, cur_num_cols)
        for num_idx, num_col in enumerate(cur_num_cols):
            x = np.asarray(X[num_col].to_numpy(), dtype=_crit_np_dtype())
            x64 = np.asarray(X[num_col].to_numpy(), dtype=np.float64)  # Intentional float64: subtracted from / divided by float64 group statistics
            grouped = gb[num_col]
            # Mean / std lookups are always needed for the residual variants
            # even if the user didn't request them as broadcast stats.
            if batch_moments is not None:
                mean_series = pd.Series(batch_moments[0][:, num_idx], index=batch_moments[2])
                std_series = pd.Series(batch_moments[1][:, num_idx], index=batch_moments[2])
            else:
                mean_series = grouped.mean()
                std_series = grouped.std(ddof=1)
            # Keys built from the RAW group column (native dtype) - canonicalise
            # so they match the canonical per-row keys (group_key_strings) at
            # both fit and a dtype-drifted predict (int<->float).
            lookup_mean = {canonical_group_token(k): float(v) for k, v in mean_series.items()}
            lookup_std = {canonical_group_token(k): (float(v) if np.isfinite(v) else 0.0) for k, v in std_series.items()}
            global_mean = _global_value_for_stat(x, "mean")
            global_std = _global_value_for_stat(x, "std")

            # ---- Broadcast each requested stat ----
            for stat in stats:
                # mean / std are already materialised above for the z / ratio residuals; reuse them instead of
                # re-running the groupby.agg() a second time. grouped.mean()/std(ddof=1) == agg("mean")/agg("std").
                if stat == "mean":
                    agg_series = mean_series
                elif stat == "std":
                    agg_series = std_series
                else:
                    agg_series = grouped.agg(agg_func_for_stat(stat, STAT_NAMES, "grouped_agg"))
                # A group whose statistic is non-finite (e.g. an all-NaN column) is left out of the lookup so it takes the global fallback like an unseen group;
                # std keeps 0.0 there, as a one-row group has an undefined std that is the natural zero spread (same as ``lookup_std``).
                _nonfinite_fill = 0.0 if stat == "std" else None
                lookup = {
                    canonical_group_token(k): float(v) if np.isfinite(v) else _nonfinite_fill
                    for k, v in agg_series.items()
                    if np.isfinite(v) or _nonfinite_fill is not None
                }
                if stat == "nunique":
                    # The whole-population
                    # np.unique(finite).size fallback used to emit a WILDLY out-of-distribution value for
                    # an unseen group (confirmed by direct execution: real per-group nunique 241-283 vs a
                    # global fallback of 4882, ~18x, at n=5000/20 groups) - every OTHER stat's fallback
                    # stays on the SAME SCALE as a per-group value (a population mean/std/min/max/median IS
                    # a plausible per-group value), but the whole-population cardinality is not a plausible
                    # per-group cardinality. Use the median PER-GROUP nunique across fit-time groups instead
                    # - scale-consistent with every other stat's fallback.
                    global_value = float(np.median(agg_series.to_numpy())) if len(agg_series) else 0.0
                else:
                    global_value = _global_value_for_stat(x, stat)
                broadcast = _broadcast_lookup(g_keys, lookup, global_value)
                name = engineered_name_grouped_agg(num_col, group_col, stat)
                encoded[name] = broadcast
                raw_recipes[name] = {
                    "group_col": group_col,
                    "num_col": num_col,
                    "stat": stat,
                    "op": "broadcast",
                    "group_lookup_dict": lookup,
                    "global_value": global_value,
                    "lookup_mean": lookup_mean,
                    "lookup_std": lookup_std,
                    "global_mean": global_mean,
                    "global_std": global_std,
                }

            # ---- z-within-group residual ----
            per_row_mean = _broadcast_lookup(g_keys, lookup_mean, global_mean, np.float64)  # Intentional float64: the group lookups feed the double-precision z-score, narrowed only at the end
            per_row_std = _broadcast_lookup(g_keys, lookup_std, global_std, np.float64)
            per_row_std = np.where(per_row_std > 0.0, per_row_std, 1.0)
            zscore = np.nan_to_num(
                (x64 - per_row_mean) / per_row_std, nan=0.0, posinf=0.0, neginf=0.0,
            ).astype(_crit_np_dtype(), copy=False)  # narrowed AFTER the double-precision arithmetic
            z_name = engineered_name_grouped_z(num_col, group_col)
            encoded[z_name] = zscore
            raw_recipes[z_name] = {
                "group_col": group_col,
                "num_col": num_col,
                "stat": "mean",
                "op": "z_within",
                "group_lookup_dict": lookup_mean,
                "global_value": global_mean,
                "lookup_mean": lookup_mean,
                "lookup_std": lookup_std,
                "global_mean": global_mean,
                "global_std": global_std if global_std > 0.0 else 1.0,
            }

            # ---- ratio-to-group residual ----
            denom = np.where(np.abs(per_row_mean) > 1e-12, per_row_mean, np.nan)
            ratio = np.nan_to_num(x64 / denom, nan=1.0, posinf=1.0, neginf=1.0).astype(_crit_np_dtype(), copy=False)
            r_name = engineered_name_grouped_ratio(num_col, group_col)
            encoded[r_name] = ratio
            raw_recipes[r_name] = {
                "group_col": group_col,
                "num_col": num_col,
                "stat": "mean",
                "op": "ratio",
                "group_lookup_dict": lookup_mean,
                "global_value": global_mean,
                "lookup_mean": lookup_mean,
                "lookup_std": lookup_std,
                "global_mean": global_mean,
                "global_std": global_std if global_std > 0.0 else 1.0,
            }

    enc_df = pd.DataFrame(encoded, index=X.index, copy=False)
    return enc_df, raw_recipes

def apply_grouped_agg(X_test: pd.DataFrame, recipe: dict) -> np.ndarray:
    """Replay one grouped-agg column from the stored recipe dict, reading
    only ``X_test``. ``op`` selects the variant: ``broadcast`` (per-group
    stat), ``z_within`` (per-group z-score), ``ratio`` (x / per-group mean).
    """
    if not isinstance(X_test, pd.DataFrame):
        raise TypeError(f"apply_grouped_agg: X_test must be a DataFrame; got " f"{type(X_test).__name__}")
    group_col = recipe["group_col"]
    num_col = recipe["num_col"]
    op = recipe.get("op", "broadcast")
    if group_col not in X_test.columns or num_col not in X_test.columns:
        raise KeyError(f"apply_grouped_agg: missing column(s) {group_col!r}/{num_col!r} " f"from X_test")
    g_keys = group_key_strings(X_test[group_col])
    x = np.asarray(X_test[num_col].to_numpy(), dtype=np.float64)  # Intentional float64: the deviation from a group mean / the lag difference is a subtraction of nearly equal numbers, float32 operands lose it for a column with a large offset

    if op == "broadcast":
        lookup = dict(recipe["group_lookup_dict"])
        global_value = float(recipe["global_value"])
        return _broadcast_lookup(g_keys, lookup, global_value)

    lookup_mean = dict(recipe["lookup_mean"])
    global_mean = float(recipe["global_mean"])
    per_row_mean = _broadcast_lookup(g_keys, lookup_mean, global_mean, np.float64)  # Intentional float64: subtracted from the float64 column

    if op == "z_within":
        lookup_std = dict(recipe["lookup_std"])
        global_std = float(recipe.get("global_std", 1.0)) or 1.0
        per_row_std = _broadcast_lookup(g_keys, lookup_std, global_std, np.float64)  # Intentional float64: the group lookups feed the double-precision z-score, narrowed only at the end
        per_row_std = np.where(per_row_std > 0.0, per_row_std, 1.0)
        return np.asarray(np.nan_to_num(
            (x - per_row_mean) / per_row_std, nan=0.0, posinf=0.0, neginf=0.0,
        )).astype(_crit_np_dtype(), copy=False)
    if op == "ratio":
        denom = np.where(np.abs(per_row_mean) > 1e-12, per_row_mean, np.nan)
        return np.asarray(np.nan_to_num(x / denom, nan=1.0, posinf=1.0, neginf=1.0)).astype(_crit_np_dtype(), copy=False)
    raise ValueError(f"apply_grouped_agg: unknown op {op!r}")

def _apply_grouped_agg_recipe(recipe, X) -> np.ndarray:
    """Adapter consumed by ``engineered_recipes.apply_recipe``: pulls the
    stored payload out of ``recipe.extra`` and replays via
    :func:`apply_grouped_agg`."""
    group_col = str(recipe.extra["group_col"])
    num_col = str(recipe.extra["num_col"])
    X_view = coerce_X_for_grouped(X, group_col, num_col, recipe.name)
    return apply_grouped_agg(
        X_view,
        {
            "group_col": group_col,
            "num_col": num_col,
            "stat": str(recipe.extra.get("stat", "mean")),
            "op": str(recipe.extra.get("op", "broadcast")),
            "group_lookup_dict": dict(recipe.extra.get("group_lookup_dict", {})),
            "global_value": float(recipe.extra.get("global_value", 0.0)),
            "lookup_mean": dict(recipe.extra.get("lookup_mean", {})),
            "lookup_std": dict(recipe.extra.get("lookup_std", {})),
            "global_mean": float(recipe.extra.get("global_mean", 0.0)),
            "global_std": float(recipe.extra.get("global_std", 1.0)),
        },
    )

def grouped_agg_with_recipes(
    X: pd.DataFrame,
    *,
    group_cols: Optional[Sequence[str]] = None,
    num_cols: Optional[Sequence[str]] = None,
    stats: Sequence[str] = STAT_NAMES,
) -> tuple[pd.DataFrame, list[str], list[EngineeredRecipe]]:
    """Append grouped-agg columns and emit one recipe per engineered column."""
    from .engineered_recipes import build_grouped_agg_recipe

    if not group_cols or not num_cols:
        return X, [], []
    group_cols = [c for c in group_cols if c in X.columns]
    num_cols = [c for c in num_cols if c in X.columns]
    if not group_cols or not num_cols:
        return X, [], []
    enc_df, raw_recipes = generate_grouped_agg_features(
        X, group_cols, num_cols, stats=stats,
    )
    if enc_df.empty:
        return X, [], []
    X_aug = pd.concat([X, enc_df], axis=1)
    appended = list(enc_df.columns)
    recipes = [build_grouped_agg_recipe(name=name, **raw_recipes[name]) for name in appended]
    return X_aug, appended, recipes

# ---------------------------------------------------------------------------
# CMI-uplift scorer / gate
# ---------------------------------------------------------------------------

_HELDOUT_SPLITS = 25  # row splits whose median z is the held-out statistic (one split is unstable, MR11-87)


def _heldout_z_by_column(eng_X: pd.DataFrame, raw_X: pd.DataFrame, y_bin: np.ndarray, eng_to_source: dict) -> dict:
    """``{engineered column: median held-out z}`` over the fixed row splits, for the columns whose source is in ``raw_X`` (see ``_grouped_agg_heldout_uplift``)."""
    if y_bin.size <= 1:
        return {}
    from ._grouped_agg_heldout_uplift import heldout_marginal_gain, source_fine_bins

    source_bins: dict = {}
    # the z is the MEDIAN over fixed row splits (seeds 0..24): one split is unstable (a partition fitted on a single half can lose to the aggregate on the other), the median is not
    splits = []
    for seed in range(_HELDOUT_SPLITS):
        perm = np.random.default_rng(seed).permutation(y_bin.size)
        splits.append((perm[: y_bin.size // 2], perm[y_bin.size // 2 :]))
    heldout: dict = {}
    for col in eng_X.columns:
        src = eng_to_source.get(col)
        if src and src in raw_X.columns:
            fine = source_bins.get(src)
            if fine is None:
                fine = source_bins[src] = source_fine_bins(raw_X[src].to_numpy())  # the fine bins do not depend on the split: once per source
            zs = [heldout_marginal_gain(eng_X[col].to_numpy(), raw_X[src].to_numpy(), y_bin, fit_rows, eval_rows, fine=fine)[1] for fit_rows, eval_rows in splits]
            heldout[col] = float(np.median(zs))
    return heldout


def score_grouped_agg_by_cmi_uplift(
    raw_X: pd.DataFrame,
    eng_X: pd.DataFrame,
    y: np.ndarray,
    base_cols: Sequence[str],
    *,
    n_bins: int = 10,
    eng_to_source: Optional[dict] = None,
    support_cache: "dict | None" = None,
    heldout_uplift: bool = False,
) -> pd.DataFrame:
    """Rank engineered aggregates by ``CMI(agg; y | base_cols)`` and gate by
    uplift over the source num_col's own marginal ``MI(num_col; y)``.

    ``heldout_uplift=True`` adds the held-out marginal redundancy test of ``_grouped_agg_heldout_uplift``: the aggregate is compared with the best partition of its
    source, fitted on one half of the rows and measured on the other, and its ``z`` is recorded in the ``heldout_z`` column. The default keeps the conditional ``uplift``.

    Reuses the Layer 60 CMI primitives (``score_candidates_by_cmi`` for the
    conditional term, ``_cmi_from_binned`` for the marginal source MI).

    Parameters
    ----------
    raw_X : DataFrame
        Original (pre-engineering) frame holding ``base_cols`` and the source
        num_cols.
    eng_X : DataFrame
        Engineered aggregate columns to score.
    y : ndarray
        Target.
    base_cols : sequence of str
        Conditioning support - typically the raw columns already present.
    eng_to_source : dict or None
        Maps each engineered column name to its source num_col name (for the
        uplift baseline). When ``None``, the uplift baseline is 0 (pure CMI
        ranking, no redundancy gate).

    Returns
    -------
    DataFrame sorted by ``cmi`` descending with columns
    ``[engineered_col, source_col, cmi, source_mi, uplift]``.
    """
    from ._mi_greedy_cmi_fe import (
        score_candidates_by_cmi,
        _quantile_bin,
        _cmi_from_binned,
        quantile_bin_columns,
    )

    if eng_X.shape[1] == 0:
        return pd.DataFrame(columns=["engineered_col", "source_col", "cmi", "source_mi", "uplift"])
    y_arr = np.asarray(y)
    if not np.issubdtype(y_arr.dtype, np.integer):
        y_arr = _dense_target_codes(y_arr)
    y_bin = y_arr.astype(np.int64)

    base_cols = [c for c in base_cols if c in raw_X.columns]
    X_support = raw_X[base_cols] if base_cols else None
    cmi = score_candidates_by_cmi(eng_X, y_arr, X_support, nbins=n_bins, support_cache=support_cache)

    # Marginal MI of each source num_col (uplift baseline), computed once.
    source_mi_cache: dict[str, float] = support_cache.setdefault("source_mi", {}) if support_cache is not None else {}
    eng_to_source = eng_to_source or {}

    # The source columns are binned together once (one parallel block), not one column at a time on first use.
    _src_cols = [c for c in dict.fromkeys(eng_to_source.values()) if c and c in raw_X.columns]
    _src_bins: dict = support_cache.setdefault("src_bins", {}) if support_cache is not None else {}
    _src_missing = [c for c in _src_cols if c not in _src_bins]
    if _src_missing:
        _src_bins.update(zip(_src_missing, quantile_bin_columns(raw_X[_src_missing].to_numpy(), n_bins)))

    def _source_mi(col: str) -> float:
        """Memoized marginal MI(source col, y) used as the uplift baseline (an engineered stat should beat its source's own signal)."""
        if col in source_mi_cache:
            return source_mi_cache[col]
        if col not in raw_X.columns:
            # Unknown, not zero: a 0.0 baseline made ``uplift = cmi - 0`` clear the gate for any candidate whose
            # source is missing from raw_X, bypassing the redundancy-vs-source check entirely. NaN fails ``>=``.
            source_mi_cache[col] = float("nan")
            return float("nan")
        x_bin = _src_bins[col] if col in _src_bins else _quantile_bin(raw_X[col].to_numpy(), nbins=n_bins)
        mi = _cmi_from_binned(x_bin, y_bin, None)
        source_mi_cache[col] = float(mi)
        return float(mi)

    rows = []
    heldout = _heldout_z_by_column(eng_X, raw_X, y_bin, eng_to_source) if heldout_uplift else {}
    for col in eng_X.columns:
        src = eng_to_source.get(col)
        smi = _source_mi(src) if src else 0.0
        c = float(cmi.get(col, 0.0))
        row = {
            "engineered_col": col,
            "source_col": src,
            "cmi": c,
            "source_mi": smi,
            "uplift": c - smi,
        }
        if heldout_uplift:
            row["heldout_z"] = float(heldout.get(col, np.nan))
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values("cmi", ascending=False, kind="mergesort").reset_index(drop=True)

# ---------------------------------------------------------------------------
# End-to-end pipeline with auto-detection
# ---------------------------------------------------------------------------

def _dense_target_codes(y) -> np.ndarray:
    """Dense int64 class codes of ``y``; a continuous target with more than 32 distinct values is decile-binned first, never int-truncated."""
    y_arr = np.asarray(y)
    if y_arr.dtype.kind in "fc" and int(np.unique(y_arr).size) > 32:
        try:
            y_arr = np.asarray(pd.qcut(y_arr, q=10, labels=False, duplicates="drop"))
        except Exception as e:
            log_throttle(logger, "grouped_agg_target_qcut_failed", logging.WARNING, "grouped_agg: decile-binning the continuous target failed (%s: %s); one class per distinct value", type(e).__name__, e)
    _, codes = np.unique(y_arr, return_inverse=True)
    return np.asarray(codes, dtype=np.int64)

def _marginal_mis_batched(cols: Sequence[str], binned: Sequence[np.ndarray], y_bin) -> "Optional[dict]":
    """``{column: MI(column; y)}`` of the binned columns in ONE batched device workload, or ``None`` when the device CMI is off or fails (the caller scores them one by one).

    The batched CMI without a conditioning code is the marginal MI with the Miller-Madow term, the value of the per-column call (to rounding)."""
    try:
        from ._mi_greedy_cmi_fe_steps import _cmi_candidates_on_device

        n = int(length_of(y_bin))
        if len(cols) < 2 or not _cmi_candidates_on_device(n=n, p=len(cols), min_p=2):
            return None
        from ._fe_batched_mi import batched_cmi_gpu

        mat = np.column_stack([np.asarray(b).ravel() for b in binned])
        y_host = np.asarray(y_bin).ravel()
        if y_host.size and int(y_host.min()) >= 0 and int(mat.min()) >= 0:
            # the marginal path of the batched CMI (no conditioning code) with the widths read from the host arrays: no range guards, no width reads
            vals = np.asarray(batched_cmi_gpu(mat, y_host, None, kx=int(mat.max()) + 1, ky=int(y_host.max()) + 1, codes_trusted=True), dtype=np.float64)  # Intentional float64: MI statistic vector
        else:
            vals = np.asarray(batched_cmi_gpu(mat, y_host, np.zeros(n, dtype=np.int64)), dtype=np.float64)  # Intentional float64: MI statistic vector
        if vals.shape != (len(cols),) or not np.isfinite(vals).all():
            return None
        return {c: float(v) for c, v in zip(cols, vals)}
    except Exception as exc:
        log_throttle(logger, "grouped_agg_batched_marginal_mi_failed", logging.WARNING, "batched marginal MI unavailable (%s); scoring the columns one by one", exc)
        return None


def _filter_num_cols_by_relevance(
    X: pd.DataFrame, y, num_cols: Sequence[str], *, n_bins: int = 10,
    rel_ratio: float = 0.10, abs_floor: float = 0.01,
) -> list[str]:
    """Keep auto-detected ``num_cols`` that carry marginal information about ``y``; drop those indistinguishable from noise.

    A grouped aggregate of a source independent of y re-encodes only the group key's own marginal info (constant within group), so
    it adds nothing the group identity already provides - but its in-sample CMI ties the genuine signal aggregate, letting the
    screen pick a noise aggregate. A column is kept when its marginal MI(x; y) clears BOTH a relative bar (``rel_ratio`` x the most
    relevant column's MI, so a few weak-but-real columns survive alongside the strongest) AND a small absolute floor (``abs_floor``,
    above the plug-in binning-bias noise level). Best-effort: on any failure return the input unchanged (never lose real columns)."""
    cols = [c for c in num_cols if c in X.columns]
    if len(cols) <= 1:
        return cols
    try:
        from ._mi_greedy_cmi_fe import _cmi_from_binned, quantile_bin_columns
        y_bin = _dense_target_codes(y)
        binned = list(quantile_bin_columns(X[cols].to_numpy(), n_bins))
        mis = _marginal_mis_batched(cols, binned, y_bin)
        if mis is None:
            mis = {c: float(_cmi_from_binned(xb, y_bin, None)) for c, xb in zip(cols, binned)}
        m_max = max(mis.values())
        if m_max <= 0.0:
            return cols
        thr = max(float(abs_floor), float(rel_ratio) * m_max)
        kept = [c for c in cols if mis[c] >= thr]
        return kept or cols
    except Exception as _e:
        logger.debug("grouped_agg num_col relevance filter failed (%s); using unfiltered auto set.", _e)
        return cols

def hybrid_grouped_agg_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    group_cols: Optional[Sequence[str]] = None,
    num_cols: Optional[Sequence[str]] = None,
    stats: Sequence[str] = STAT_NAMES,
    top_k: int = 10,
    n_bins: int = 10,
    min_cmi: float = 1e-4,
    min_uplift: float = 0.0,
) -> tuple[pd.DataFrame, list[str], list[EngineeredRecipe], pd.DataFrame]:
    """End-to-end grouped-agg FE pipeline.

    1. Auto-detect ``group_cols`` (int-as-cat heuristic, cardinality 3..500)
       and ``num_cols`` (continuous) when not supplied.
    2. Materialise every (group, num, stat) broadcast + z / ratio residual.
    3. Score by ``CMI(agg; y | base_cols)`` and gate by uplift over the source
       num_col marginal MI; keep the top ``top_k`` survivors.
    4. Append survivors to X; return ``(X_aug, appended, recipes, scores)``.

    ``y`` is consumed ONLY by the CMI scorer / gate; the recipes carry no y
    reference, so transform-time replay is leakage-free.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"hybrid_grouped_agg_fe: X must be a pandas DataFrame; got " f"{type(X).__name__}")
    if group_cols is None or len(group_cols) == 0:
        group_cols = auto_detect_group_cols(X, caller="grouped_agg")
    else:
        group_cols = [c for c in group_cols if c in X.columns]
    if not group_cols:
        return X, [], [], pd.DataFrame()
    _num_cols_auto = num_cols is None or len(num_cols) == 0
    if _num_cols_auto:
        num_cols = _auto_detect_num_cols(X, group_cols)
        # y-aware relevance filter (auto-detect only). A grouped aggregate of a source column that is INDEPENDENT of y can only
        # re-encode the group key's own marginal info about y (the aggregate is constant within each group), so it adds nothing the
        # group identity does not already carry - yet its in-sample CMI ties the genuine signal aggregate, letting the downstream
        # screen pick a pure-noise aggregate by chance. Restrict the auto-detected sources to those with marginal MI about y above a
        # noise floor so only columns carrying real signal (e.g. a per-group-mean-driven x) get aggregated. Manual num_cols (caller
        # supplied) are trusted as-is and never filtered. Best-effort: any failure falls back to the unfiltered auto set.
        num_cols = _filter_num_cols_by_relevance(X, y, num_cols, n_bins=n_bins)
    else:
        assert num_cols is not None  # _num_cols_auto is False here, so num_cols was not None/empty above
        num_cols = [c for c in num_cols if c in X.columns]
    if not num_cols:
        return X, [], [], pd.DataFrame()

    enc_df, raw_recipes = generate_grouped_agg_features(
        X, group_cols, num_cols, stats=stats,
    )
    if enc_df.empty:
        return X, [], [], pd.DataFrame()

    base_cols = list(num_cols)  # condition on the raw source cols
    eng_to_source = {name: raw_recipes[name]["num_col"] for name in enc_df.columns}
    scores = score_grouped_agg_by_cmi_uplift(
        X, enc_df, y, base_cols, n_bins=n_bins, eng_to_source=eng_to_source,
    )
    # Gate: positive CMI above floor AND uplift over source marginal MI.
    keep = scores[(scores["cmi"] >= float(min_cmi)) & (scores["uplift"] >= float(min_uplift))]
    winners = list(keep["engineered_col"].head(int(top_k)))
    if not winners:
        return X, [], [], scores

    from .engineered_recipes import build_grouped_agg_recipe

    X_aug = pd.concat([X, enc_df[winners]], axis=1)
    recipes = [build_grouped_agg_recipe(name=name, **raw_recipes[name]) for name in winners]
    return X_aug, winners, recipes, scores
