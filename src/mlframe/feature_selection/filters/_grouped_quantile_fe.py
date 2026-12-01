"""Per-group histogram + quantile FE with target-aware edges (Layer 88, 2026-06-01).

NVIDIA cuDF Kaggle-Grandmaster blog technique #2 (companion to the Layer 87
grouped multi-stat aggregator). Where Layer 87 broadcasts a per-group scalar
statistic (mean / std / ...), Layer 88 captures the *distributional* position
of a row WITHIN its group:

* ``percentile-rank-within-group`` - the empirical CDF position of a row's
  value among the values of its own group, i.e. ``P(X <= x | group)``. A row
  sitting at the group's median maps to ~0.5 regardless of the group's
  absolute location / scale. This recovers signals where ``y`` depends on
  whether ``x`` is low / high *relative to its group's distribution*, not on
  ``x`` itself nor on any single group moment (Layer 87 mean / std miss it
  whenever the discriminating structure is bimodal-within-group).
* ``group quantile spread`` - per-group IQR (``q75 - q25``) and
  ``p90 - p10`` broadcast back to rows. A dispersion feature: the WIDTH of a
  group's distribution, orthogonal to the group's centre.

Target-aware group bins (the IT enhancement)
---------------------------------------------

Instead of fixed quantile edges, :func:`generate_target_aware_group_bins`
finds, *per group*, the bin edges that MAXIMISE ``I(bin; y)`` via the
Fayyad-Irani MDLP supervised binner (reused from ``_adaptive_nbins``). To stay
leak-safe the supervised edges are fit on K-fold OOF splits (the same
round-robin fold assignment Layer 33 uses for K-fold target encoding): a row's
bin index is assigned from edges fit on the OTHER folds, so the bin a row lands
in never saw that row's own ``y``. The fitted per-group edges (refit on all
folds) are stored in the recipe for leak-free test-time replay.

Leakage safety (CRITICAL)
-------------------------

* ``grouped_quantile`` recipes store ONLY the per-group sorted-value arrays (or
  fixed quantile breakpoints) computed on TRAIN; replay reads only X. Unseen
  groups fall back to the global (pooled) quantiles fit at train time.
* ``target_aware_group_bin`` recipes store the per-group MDLP edges refit on
  ALL train rows after the OOF scoring pass; the OOF assignment is used ONLY to
  compute the leak-safe MI uplift score, never persisted. Replay maps a row's
  value through ``searchsorted`` on its group's stored edges - a pure function
  of X. No ``y`` reference is captured in either recipe kind.
"""
from __future__ import annotations

from mlframe.system import host_memory
from mlframe.feature_selection.filters._fe_frame_ops import fe_column_values
from ._grouped_coerce_shared import auto_detect_group_cols, coerce_X_for_grouped, auto_detect_num_cols_skip_grp as _auto_detect_num_cols, broadcast_lookup as _broadcast_lookup

import functools
import logging
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ._numba_utils_shared import radix_order_f64
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
import pandas as pd

from ._internals import group_key_strings
from ._fe_gain_stats import has_few_distinct
from ._y_encoding import encode_y_for_classif_mi
from ._added_information_gate import passes_added_information
from typing import TYPE_CHECKING
from mlframe.utils.log_throttle import log_throttle
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_QUANTILES",
    "engineered_name_grouped_pctrank",
    "engineered_name_grouped_iqr",
    "engineered_name_grouped_p90p10",
    "engineered_name_target_aware_bin",
    "generate_grouped_quantile_features",
    "generate_target_aware_group_bins",
    "apply_grouped_quantile",
    "apply_target_aware_group_bin",
    "score_grouped_quantile_by_mi_uplift",
    "hybrid_grouped_quantile_fe",
]

DEFAULT_QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)

# Minimum per-group sample size to fit a trustworthy within-group quantile /
# supervised bin; smaller groups fall back to the pooled global edges.
_MIN_GROUP_SIZE = 8

def engineered_name_grouped_pctrank(num_col: str, group_col: str) -> str:
    """Column name for the percentile-rank-within-group feature of ``num_col`` grouped by ``group_col``."""
    return f"grppct({num_col}|{group_col})"

def engineered_name_grouped_iqr(num_col: str, group_col: str) -> str:
    """Column name for the per-group IQR (q75-q25) spread broadcast of ``num_col`` grouped by ``group_col``."""
    return f"grpiqr({num_col}|{group_col})"

def engineered_name_grouped_p90p10(num_col: str, group_col: str) -> str:
    """Column name for the per-group p90-p10 spread broadcast of ``num_col`` grouped by ``group_col``."""
    return f"grpp90p10({num_col}|{group_col})"

def engineered_name_target_aware_bin(num_col: str, group_col: str) -> str:
    """Column name for the target-aware (MDLP-supervised) per-group bin index of ``num_col`` grouped by ``group_col``."""
    return f"grptabin({num_col}|{group_col})"

# ---------------------------------------------------------------------------
# Percentile-rank-within-group + spread
# ---------------------------------------------------------------------------

from ._grouped_quantile_ranks import (  # noqa: F401  -- carved: percentile rank within a group
    _sorted_linear_quantiles,
    _member_pct_ranks_njit,
    _member_pct_ranks,
    _member_pct_ranks_numpy,
    _pct_rank_in_sorted,
)

def _quantile_recipe(group_col: str, num_col: str, op: str, group_sorted: Any, global_sorted: Any, iqr_lookup: dict, p90p10_lookup: dict, global_iqr: float,
                     global_p90p10: float, quantiles: Any) -> dict:
    """The replay recipe of one grouped-quantile column (``op``: ``pct_rank``, ``iqr`` or ``p90p10``) for :func:`apply_grouped_quantile`."""
    return {
        "group_col": group_col,
        "num_col": num_col,
        "op": op,
        "group_sorted": group_sorted,
        "global_sorted": global_sorted,
        "iqr_lookup": iqr_lookup,
        "p90p10_lookup": p90p10_lookup,
        "global_iqr": global_iqr,
        "global_p90p10": global_p90p10,
        "quantiles": list(quantiles),
    }


def _groups_on_host(x: np.ndarray, group_rows: dict, global_sorted: np.ndarray, global_iqr: float, global_p90p10: float) -> tuple:
    """``(group_sorted, iqr_lookup, p90p10_lookup, pct_out)`` of one numeric column over the groups, the per-group host loop: a radix order of the finite values, the average-rank percentiles, the
    linear quantiles read off the sorted segment; a group below ``_MIN_GROUP_SIZE`` finite values takes the pooled column."""
    pct_out = np.empty(x.shape, dtype=_crit_np_dtype())
    # Per-group sorted-value arrays (str-keyed) for the CDF position.
    group_sorted: dict[str, np.ndarray] = {}
    iqr_lookup: dict[str, float] = {}
    p90p10_lookup: dict[str, float] = {}

    for gv, rows in group_rows.items():
        vals = x[rows]
        finite = np.isfinite(vals)
        fin = vals[finite]
        pct_vals = None
        if fin.size >= _MIN_GROUP_SIZE:
            # one stable argsort gives the sorted values AND the rank position of every member, so the group's own values need no binary search
            # (a radix order of the finite values: the same permutation as the stable comparison argsort, about 3 times faster)
            order = radix_order_f64(np.ascontiguousarray(fin, dtype=np.float64))  # Intentional float64: radix_order_f64 takes float64 keys
            sv = fin[order]
            pct_vals = _member_pct_ranks(order, sv, vals, finite)
            # Same linear-interpolation quantiles as np.quantile(fin, q), read off the sorted array (exact, no second partition per call).
            q25, q75, p10, p90 = _sorted_linear_quantiles(sv, (0.25, 0.75, 0.10, 0.90))
            group_iqr = float(q75 - q25)
            group_p90p10 = float(p90 - p10)
        else:
            sv = global_sorted
            group_iqr = global_iqr
            group_p90p10 = global_p90p10
        group_sorted[str(gv)] = sv  # an array: only the winners' recipes convert it (build_grouped_quantile_recipe); a list per group of every candidate held the GIL
        iqr_lookup[str(gv)] = group_iqr
        p90p10_lookup[str(gv)] = group_p90p10
        # Fit ranks each train value within a sorted set that INCLUDES itself, whereas replay ranks a test
        # value against the stored train-only sorted array: a small systematic ~1/m per-group distributional
        # offset (not a y-leak). Acceptable and unchanged by design; documented so a future reader does not
        # mistake it for a fit/serve skew (mrmr_critique FE-F6).
        pct_out[rows] = pct_vals if pct_vals is not None else _pct_rank_in_sorted(sv, vals)

    return group_sorted, iqr_lookup, p90p10_lookup, pct_out


def _groups_from_device(c: int, stats: dict, x: np.ndarray, group_rows: dict, global_sorted: np.ndarray, global_iqr: float, global_p90p10: float) -> tuple:
    """:func:`_groups_on_host` for column ``c`` of a block whose percentile ranks, sorted segments and spreads came from :mod:`._grouped_quantile_gpu` (equal to the host loop bit for bit); a group below
    ``_MIN_GROUP_SIZE`` rows takes the pooled column as the host loop does."""
    seg = stats["seg"]
    group_sorted: dict[str, np.ndarray] = {}
    iqr_lookup: dict[str, float] = {}
    p90p10_lookup: dict[str, float] = {}
    pct_out = stats["pct"][c].copy()
    for g, (gv, rows) in enumerate(group_rows.items()):
        if int(seg[g + 1] - seg[g]) >= _MIN_GROUP_SIZE:
            group_sorted[str(gv)] = stats["sorted"][c, seg[g] : seg[g + 1]]
            iqr_lookup[str(gv)] = float(stats["iqr"][c, g])
            p90p10_lookup[str(gv)] = float(stats["p90p10"][c, g])
        else:
            group_sorted[str(gv)] = global_sorted
            iqr_lookup[str(gv)] = global_iqr
            p90p10_lookup[str(gv)] = global_p90p10
            pct_out[rows] = _pct_rank_in_sorted(global_sorted, x[rows])
    return group_sorted, iqr_lookup, p90p10_lookup, pct_out


def _device_group_stats(X: "pd.DataFrame", cols: list, g_keys: np.ndarray, group_rows: dict) -> dict:
    """``{numeric column: (block stats, row of the column in the block)}`` for the all-finite float32 columns of ``cols`` over the groups of ``g_keys``, from the batched forms of
    :mod:`._grouped_quantile_gpu` (the device or the numba form per the kernel-tuning cache), or ``{}`` when they do not apply (another criterion dtype, the group order differs from the host's)."""
    if _crit_np_dtype() != np.float32 or not cols:
        return {}
    try:
        from ._grouped_quantile_gpu import grouped_stats_block

        codes, uniques = pd.factorize(g_keys)
        if [str(u) for u in uniques] != [str(k) for k in group_rows]:
            return {}
        columns = [(c, np.ascontiguousarray(X[c].to_numpy(), dtype=np.float32)) for c in cols]
        columns = [(c, x) for c, x in columns if np.isfinite(x).all()]
        if not columns:
            return {}
        stats = grouped_stats_block(np.stack([x for _c, x in columns]), codes.astype(np.int64), len(uniques))
        return {} if stats is None else {c: (stats, i) for i, (c, _x) in enumerate(columns)}
    except Exception as exc:
        log_throttle(logger, "grouped_quantile_device_stats", logging.WARNING, "grouped-quantile batched statistics not used (%s: %s); the per-group host loop", type(exc).__name__, exc)
        return {}


def _pct_rank_scrubbed(pct: np.ndarray) -> np.ndarray:
    """A within-group percentile-rank column with NaN -> 0.5, +inf -> 1 and -inf -> 0. An all-finite column (the usual case) is returned as it is after one test pass:
    ``nan_to_num`` took 5.6 ms a column at 100000 rows whether or not anything needed replacing."""
    return pct if bool(np.isfinite(pct).all()) else np.nan_to_num(pct, nan=0.5, posinf=1.0, neginf=0.0)


@fe_timed("grouped_quantile")
def generate_grouped_quantile_features(
    X: pd.DataFrame,
    group_cols: Sequence[str],
    num_cols: Sequence[str],
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Compute per-(group_col, num_col) percentile-rank-within-group plus the
    group IQR / p90-p10 spread broadcasts.

    Returns ``(enc_df, raw_recipes)`` where ``raw_recipes[name]`` is the kwargs
    dict for :func:`engineered_recipes.build_grouped_quantile_recipe`.

    Each recipe stores the per-group SORTED value array (for the percentile
    variant) or the per-group spread scalar (for IQR / p90-p10), plus the
    pooled-global fallback used for groups unseen at replay. Replay reads only
    X - no ``y`` reference is captured, so transform() is leakage-free.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"generate_grouped_quantile_features: X must be a pandas DataFrame; " f"got {type(X).__name__}")
    group_cols = [c for c in group_cols if c in X.columns]
    quantiles = tuple(float(q) for q in quantiles if 0.0 <= float(q) <= 1.0)
    encoded: dict[str, np.ndarray] = {}
    raw_recipes: dict[str, dict] = {}
    if not group_cols:
        return pd.DataFrame(index=X.index), raw_recipes

    global_stats: dict[str, tuple] = {}
    tasks: list = []
    for group_col in group_cols:
        g_keys = group_key_strings(X[group_col])
        cur_num_cols = [c for c in num_cols if c in X.columns and c != group_col and pd.api.types.is_numeric_dtype(X[c])]
        # Row indices per group key depend only on group_col; hoist once (mirrors generate_target_aware_group_bins's
        # group_rows) instead of rebuilding the groupby-of-arange for every num_col.
        n = len(X)
        group_rows: dict[str, np.ndarray] = {str(gv): idx.to_numpy() for gv, idx in pd.Series(np.arange(n)).groupby(g_keys, sort=False)}
        device_stats = _device_group_stats(X, cur_num_cols, g_keys, group_rows)

        def _one_num_col(num_col, group_col=group_col, g_keys=g_keys, group_rows=group_rows, device_stats=device_stats):
            """The three engineered columns and recipes of one numeric column within this group column; reads only its own data, so columns may run on the pool."""
            encoded: dict[str, np.ndarray] = {}
            raw_recipes: dict[str, dict] = {}
            x = np.ascontiguousarray(X[num_col].to_numpy(), dtype=_crit_np_dtype())  # contiguous: the per-group gathers below read a strided frame column otherwise
            # The pooled sorted column and its spreads do not depend on the group column: computed once per numeric column and shared by every group column (a race between two pool threads only repeats the same computation).
            cached = global_stats.get(num_col)
            if cached is None:
                finite_all = x[np.isfinite(x)]
                global_sorted = np.sort(finite_all) if finite_all.size else np.array([], dtype=_crit_np_dtype())
                if finite_all.size:
                    # the four quantiles are read off the sorted column (equal to np.quantile bit for bit), not from four more partitions of it
                    g25, g75, g10, g90 = _sorted_linear_quantiles(global_sorted, (0.25, 0.75, 0.10, 0.90))
                    global_iqr, global_p90p10 = float(g75 - g25), float(g90 - g10)
                else:
                    global_iqr = global_p90p10 = 0.0
                cached = global_stats[num_col] = (global_sorted, global_iqr, global_p90p10)
            global_sorted, global_iqr, global_p90p10 = cached

            dev = device_stats.get(num_col)
            if dev is not None:
                group_sorted, iqr_lookup, p90p10_lookup, pct_out = _groups_from_device(dev[1], dev[0], x, group_rows, global_sorted, global_iqr, global_p90p10)
            else:
                group_sorted, iqr_lookup, p90p10_lookup, pct_out = _groups_on_host(x, group_rows, global_sorted, global_iqr, global_p90p10)

            pct_out = _pct_rank_scrubbed(pct_out)

            pct_name = engineered_name_grouped_pctrank(num_col, group_col)
            encoded[pct_name] = pct_out
            raw_recipes[pct_name] = _quantile_recipe(group_col, num_col, "pct_rank", group_sorted, global_sorted, iqr_lookup, p90p10_lookup, global_iqr, global_p90p10, quantiles)

            # IQR spread broadcast.
            iqr_out = _broadcast_lookup(g_keys, iqr_lookup, global_iqr)
            iqr_name = engineered_name_grouped_iqr(num_col, group_col)
            encoded[iqr_name] = iqr_out
            raw_recipes[iqr_name] = _quantile_recipe(group_col, num_col, "iqr", {}, [], iqr_lookup, p90p10_lookup, global_iqr, global_p90p10, quantiles)

            # p90 - p10 spread broadcast.
            p_out = _broadcast_lookup(g_keys, p90p10_lookup, global_p90p10)
            p_name = engineered_name_grouped_p90p10(num_col, group_col)
            encoded[p_name] = p_out
            raw_recipes[p_name] = _quantile_recipe(group_col, num_col, "p90p10", {}, [], iqr_lookup, p90p10_lookup, global_iqr, global_p90p10, quantiles)
            return encoded, raw_recipes

        tasks.extend(functools.partial(_one_num_col, c) for c in cur_num_cols)

    # Every (group, numeric) task of every group column on ONE pool, folded in the serial order: a pool per group column held only that column's few
    # numeric tasks and ran the group columns one after another (35 % CPU in the 100k fit while the main thread waited 1.4 s).
    from concurrent.futures import ThreadPoolExecutor

    from ._adaptive_nbins import _resolve_edge_jobs

    jobs = _resolve_edge_jobs(None, len(tasks))
    if jobs > 1 and len(tasks) > 3:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            col_results = list(pool.map(lambda t: t(), tasks))
    else:
        col_results = [t() for t in tasks]
    for enc_part, rec_part in col_results:
        encoded.update(enc_part)
        raw_recipes.update(rec_part)

    enc_df = pd.DataFrame(encoded, index=X.index, copy=False)
    return enc_df, raw_recipes

def apply_grouped_quantile(X_test: pd.DataFrame, recipe: dict) -> np.ndarray:
    """Replay one grouped-quantile column from the stored recipe, reading only
    ``X_test``. ``op`` selects the variant: ``pct_rank`` (CDF position of x in
    its group's stored sorted values), ``iqr`` / ``p90p10`` (per-group spread
    broadcast). Unseen groups fall back to the pooled global edges.
    """
    if not isinstance(X_test, pd.DataFrame):
        raise TypeError(f"apply_grouped_quantile: X_test must be a DataFrame; got " f"{type(X_test).__name__}")
    group_col = recipe["group_col"]
    num_col = recipe["num_col"]
    op = recipe.get("op", "pct_rank")
    if group_col not in X_test.columns or num_col not in X_test.columns:
        raise KeyError(f"apply_grouped_quantile: missing column(s) {group_col!r}/" f"{num_col!r} from X_test")
    g_keys = group_key_strings(X_test[group_col])
    x = np.asarray(X_test[num_col].to_numpy(), dtype=_crit_np_dtype())

    if op == "iqr":
        lookup = dict(recipe["iqr_lookup"])
        glob = float(recipe["global_iqr"])
        return _broadcast_lookup(g_keys, lookup, glob)
    if op == "p90p10":
        lookup = dict(recipe["p90p10_lookup"])
        glob = float(recipe["global_p90p10"])
        return _broadcast_lookup(g_keys, lookup, glob)
    if op == "pct_rank":
        group_sorted = recipe["group_sorted"]
        global_sorted = np.asarray(recipe["global_sorted"], dtype=_crit_np_dtype())
        # Cache per-group sorted ndarrays to avoid re-converting per row.
        cache: dict[str, np.ndarray] = {}
        out = np.empty(x.shape, dtype=_crit_np_dtype())
        for gv, idx in pd.Series(np.arange(len(x))).groupby(g_keys, sort=False):
            rows = idx.to_numpy()
            key = str(gv)
            sv = cache.get(key)
            if sv is None:
                if key in group_sorted:
                    sv = np.asarray(group_sorted[key], dtype=_crit_np_dtype())
                else:
                    sv = global_sorted
                cache[key] = sv
            out[rows] = _pct_rank_in_sorted(sv, x[rows])
        return _pct_rank_scrubbed(out)
    raise ValueError(f"apply_grouped_quantile: unknown op {op!r}")

# ---------------------------------------------------------------------------
# Target-aware per-group supervised bins (IT enhancement, OOF leak-safe)
# ---------------------------------------------------------------------------

def _fit_group_edges(vals: np.ndarray, yv: np.ndarray, n_bins: int) -> np.ndarray:
    """Supervised MDLP edges for one group's ``(vals, yv)``; falls back to
    fixed quantile edges when MDLP returns no split (degenerate / weak signal).
    Returns INNER edges (no -inf / +inf sentinels).
    """
    from ._adaptive_nbins import edges_fayyad_irani

    fin = np.isfinite(vals)
    vals = vals[fin]
    yv = yv[fin]
    if vals.size < _MIN_GROUP_SIZE or np.unique(vals).size < 2:
        return np.array([], dtype=_crit_np_dtype())
    try:
        edges = edges_fayyad_irani(vals, yv.astype(np.int64))
    except Exception as e:
        logger.warning("edges_fayyad_irani failed: %s", e)
        edges = np.array([], dtype=_crit_np_dtype())
    if edges.size == 0:
        # Fallback: fixed quantile edges capped at n_bins.
        nb = max(2, int(n_bins))
        qs = np.linspace(0.0, 1.0, nb + 1)[1:-1]
        edges = np.unique(np.quantile(vals, qs))
    return np.asarray(edges, dtype=_crit_np_dtype())

@fe_timed("target_aware_group_bins")
def generate_target_aware_group_bins(
    X: pd.DataFrame,
    y: np.ndarray,
    group_cols: Sequence[str],
    num_cols: Sequence[str],
    n_bins: int = 5,
    n_folds: int = 5,
    random_state: int = 0,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Per-group supervised bin index that maximises ``I(bin; y)`` within each
    group, assigned OOF (K-fold) to be leak-safe.

    For each (group, num) pair:

    1. Round-robin K-fold assignment over a shuffled index (Layer 33 pattern).
    2. For each fold ``f``: fit per-group MDLP edges on rows in folds ``!= f``;
       assign the bin index for fold-``f`` rows via ``searchsorted`` on their
       group's edges. The bin a row lands in never saw its own ``y``.
    3. Refit per-group edges on ALL rows for the persisted recipe (test-time
       replay), storing one inner-edge array per group + a pooled global
       fallback for unseen groups.

    Returns ``(enc_df, raw_recipes)``. The OOF bin index is the engineered
    column (leak-safe for in-fold MI scoring); the recipe carries the all-rows
    refit edges so test replay is a pure function of X.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"generate_target_aware_group_bins: X must be a pandas DataFrame; " f"got {type(X).__name__}")
    group_cols = [c for c in group_cols if c in X.columns]
    y_arr = np.asarray(y)
    y_arr = encode_y_for_classif_mi(y_arr)

    encoded: dict[str, np.ndarray] = {}
    raw_recipes: dict[str, dict] = {}
    if not group_cols:
        return pd.DataFrame(index=X.index), raw_recipes

    n = len(X)
    n_folds = max(2, int(n_folds))
    rng = np.random.default_rng(int(random_state))
    perm = rng.permutation(n)
    fold_ids = np.empty(n, dtype=np.int64)
    fold_ids[perm] = np.arange(n) % n_folds
    # train_mask/test_mask depend only on (f, fold_ids), not on group_col/num_col; precompute once
    # instead of recomputing inside the group_col x num_col x fold triple loop below.
    _fold_masks = [(fold_ids != f) for f in range(n_folds)]
    _fold_test_masks = [~m for m in _fold_masks]

    for group_col in group_cols:
        g_keys = group_key_strings(X[group_col])
        cur_num_cols = [c for c in num_cols if c in X.columns and c != group_col and pd.api.types.is_numeric_dtype(X[c])]
        # Precompute the row indices per group key once.
        group_rows: dict[str, np.ndarray] = {str(gv): idx.to_numpy() for gv, idx in pd.Series(np.arange(n)).groupby(g_keys, sort=False)}
        for num_col in cur_num_cols:
            x = np.asarray(X[num_col].to_numpy(), dtype=_crit_np_dtype())
            finite_all = x[np.isfinite(x)]
            global_edges = _fit_group_edges(finite_all, y_arr[np.isfinite(x)], n_bins) if finite_all.size else np.array([], dtype=_crit_np_dtype())

            # ---- OOF bin assignment for leak-safe MI scoring ----
            # bench-attempt-FUTURE: capping the n_folds x n_groups MDLP refits below
            # (e.g. refit only groups above a higher min-count, route the rest to global_edges)
            # changes OOF bin edges => NOT identity-safe and NOT selection-equivalent. _benchmarks/
            # bench_grouped_quantile_fe.py measured 100% of qualifying groups (n=100k, n_groups
            # 50/100/200) having per-group MDLP edges that DIFFER from the pooled global edges, so
            # any group rerouted to the global fallback gets a different searchsorted bin index for
            # every one of its rows => different oof_bin values => different MI(bin;y) => possibly
            # different downstream feature selection. Per-group divergence from global IS the whole
            # point of target-aware bins (within-group signal global edges miss), so the cap cannot
            # be made identity-preserving. Uncapped cost is bounded (0.36-0.48s @ n=100k here); revisit
            # only for pathologically high group counts, and then with a SIZE/COUNT gate, never a blanket cap.
            oof_bin = np.zeros(n, dtype=_crit_np_dtype())
            for f in range(n_folds):
                train_mask = _fold_masks[f]
                test_mask = _fold_test_masks[f]
                if not train_mask.any() or not test_mask.any():
                    continue
                # Small-group fallback edges must be fit on this fold's TRAIN rows only. Using the all-rows
                # ``global_edges`` (fit on every row INCLUDING the scored fold) let the fold's own y shape the cut
                # points that then bin it - a y-leak into the OOF MI score that can float a pure-noise tiny-group bin
                # above the gate. The persisted recipe below still uses all-rows edges (serving is out-of-sample).
                _tr_finite = train_mask & np.isfinite(x)
                fold_global_edges = _fit_group_edges(x[_tr_finite], y_arr[_tr_finite], n_bins) if _tr_finite.any() else global_edges
                for rows in group_rows.values():
                    tr = rows[train_mask[rows]]
                    te = rows[test_mask[rows]]
                    if te.size == 0:
                        continue
                    if tr.size >= _MIN_GROUP_SIZE:
                        edges = _fit_group_edges(x[tr], y_arr[tr], n_bins)
                    else:
                        edges = fold_global_edges
                    # Position inside the group's own cells (0..1), not the raw cell index: MDLP cuts a different number of times in different groups (extra cuts inside a mode
                    # on noisy labels), so index k means "high mode" in a one-cut group and "middle of the low mode" in a four-cut one.
                    # A missing x gets position 0.0 explicitly (searchsorted would place NaN above every cut, i.e. in the top cell).
                    oof_bin[te] = np.where(np.isnan(x[te]), 0.0, np.searchsorted(edges, x[te], side="right") / max(1, int(edges.size)))

            # ---- All-rows refit edges for the persisted recipe ----
            group_edges: dict[str, list] = {}
            for key, rows in group_rows.items():
                if rows.size >= _MIN_GROUP_SIZE:
                    edges = _fit_group_edges(x[rows], y_arr[rows], n_bins)
                else:
                    edges = global_edges
                group_edges[key] = np.asarray(edges, dtype=_crit_np_dtype()).tolist()

            name = engineered_name_target_aware_bin(num_col, group_col)
            encoded[name] = np.nan_to_num(oof_bin, nan=0.0)
            raw_recipes[name] = {
                "group_col": group_col,
                "num_col": num_col,
                "op": "target_aware_bin",
                "group_edges": group_edges,
                "global_edges": np.asarray(global_edges, dtype=_crit_np_dtype()).tolist(),
                "n_bins": int(n_bins),
            }

    enc_df = pd.DataFrame(encoded, index=X.index, copy=False)
    return enc_df, raw_recipes

def apply_target_aware_group_bin(X_test: pd.DataFrame, recipe: dict) -> np.ndarray:
    """Replay a target-aware group bin position from the stored per-group edges,
    reading only ``X_test``. Each row maps its value through ``searchsorted`` on
    its group's stored edges, divided by the number of edges (position 0..1 inside the
    group's own cells); unseen groups use the pooled global edges.
    """
    if not isinstance(X_test, pd.DataFrame):
        raise TypeError(f"apply_target_aware_group_bin: X_test must be a DataFrame; got " f"{type(X_test).__name__}")
    group_col = recipe["group_col"]
    num_col = recipe["num_col"]
    if group_col not in X_test.columns or num_col not in X_test.columns:
        raise KeyError(f"apply_target_aware_group_bin: missing column(s) {group_col!r}/" f"{num_col!r} from X_test")
    g_keys = group_key_strings(X_test[group_col])
    x = np.asarray(X_test[num_col].to_numpy(), dtype=_crit_np_dtype())
    group_edges = recipe["group_edges"]
    global_edges = np.asarray(recipe["global_edges"], dtype=_crit_np_dtype())
    out = np.zeros(x.shape, dtype=_crit_np_dtype())
    cache: dict[str, np.ndarray] = {}
    for gv, idx in pd.Series(np.arange(len(x))).groupby(g_keys, sort=False):
        rows = idx.to_numpy()
        key = str(gv)
        edges = cache.get(key)
        if edges is None:
            if key in group_edges:
                edges = np.asarray(group_edges[key], dtype=_crit_np_dtype())
            else:
                edges = global_edges
            cache[key] = edges
        out[rows] = np.where(np.isnan(x[rows]), 0.0, np.searchsorted(edges, x[rows], side="right") / max(1, int(edges.size)))
    return np.nan_to_num(out, nan=0.0)

# ---------------------------------------------------------------------------
# Recipe adapters consumed by engineered_recipes.apply_recipe
# ---------------------------------------------------------------------------

def _apply_grouped_quantile_recipe(recipe, X) -> np.ndarray:
    """Adapter: pulls the stored payload from ``recipe.extra`` and replays via
    :func:`apply_grouped_quantile`."""
    group_col = str(recipe.extra["group_col"])
    num_col = str(recipe.extra["num_col"])
    X_view = coerce_X_for_grouped(X, group_col, num_col, recipe.name)
    return apply_grouped_quantile(
        X_view,
        {
            "group_col": group_col,
            "num_col": num_col,
            "op": str(recipe.extra.get("op", "pct_rank")),
            "group_sorted": dict(recipe.extra.get("group_sorted", {})),
            "global_sorted": list(recipe.extra.get("global_sorted", [])),
            "iqr_lookup": dict(recipe.extra.get("iqr_lookup", {})),
            "p90p10_lookup": dict(recipe.extra.get("p90p10_lookup", {})),
            "global_iqr": float(recipe.extra.get("global_iqr", 0.0)),
            "global_p90p10": float(recipe.extra.get("global_p90p10", 0.0)),
        },
    )

def _apply_target_aware_group_bin_recipe(recipe, X) -> np.ndarray:
    """Adapter: pulls the stored payload from ``recipe.extra`` and replays via
    :func:`apply_target_aware_group_bin`."""
    group_col = str(recipe.extra["group_col"])
    num_col = str(recipe.extra["num_col"])
    X_view = coerce_X_for_grouped(X, group_col, num_col, recipe.name)
    return apply_target_aware_group_bin(
        X_view,
        {
            "group_col": group_col,
            "num_col": num_col,
            "group_edges": dict(recipe.extra.get("group_edges", {})),
            "global_edges": list(recipe.extra.get("global_edges", [])),
            "n_bins": int(recipe.extra.get("n_bins", 5)),
        },
    )

# ---------------------------------------------------------------------------
# MI-uplift scorer / gate
# ---------------------------------------------------------------------------

def _bin_columns_pooled(bin_one: "Callable[[str], Any]", cols: list) -> list:
    """``bin_one`` of every column, in order; the columns are independent and np.quantile / sort release the GIL, so they run on the edge-jobs pool."""
    from concurrent.futures import ThreadPoolExecutor

    from ._adaptive_nbins import _resolve_edge_jobs

    jobs = _resolve_edge_jobs(None, len(cols))
    if jobs > 1 and len(cols) > 1:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            return list(pool.map(bin_one, cols))
    return [bin_one(c) for c in cols]


def _sweep_grouped_quantile() -> list:
    """Host-vs-device sweep of the grouped-quantile scorer for its kernel-tuning entry."""
    from ._scorer_device_dispatch import sweep_scorer, synthetic_scorer_frame

    return sweep_scorer(lambda inp: score_grouped_quantile_by_mi_uplift(*inp)["mi"].to_numpy(), synthetic_scorer_frame)


def _grouped_quantile_mi_device(eng_X: pd.DataFrame, eng_cols: list, y_bin: np.ndarray, n_bins: int) -> dict:
    """``{column: MI}`` of the candidates the device batch scores exactly as the host binner: finite columns that are not low-cardinality integers. The host
    path cuts at the deduplicated linear quantiles of the column (np.quantile + np.unique) and the device at the same order statistics without the dedup, so a
    tied edge only relabels an empty bin: the same partition, the same plug-in MI (2026-11-03, 100k x 200: within 1e-16, same ranking; 1.86 s -> 0.011 s).
    Columns with at most ``n_bins`` distinct values (the host's float32 quantile edges can merge two of them) and columns with non-finite values stay on the host. Empty when the device is not used
    (``MLFRAME_GROUPED_QUANTILE_MI_DEVICE=0``, no GPU, or this scorer's tuned choice is the host)."""
    import os

    if os.environ.get("MLFRAME_GROUPED_QUANTILE_MI_DEVICE", "1").strip() == "0" or not eng_cols:
        return {}
    try:
        from ._gpu_policy import cuda_available_for_run

        if not cuda_available_for_run():
            return {}
        from ._scorer_device_dispatch import scorer_device_choice

        if not scorer_device_choice("grouped_quantile", len(eng_X), len(eng_cols), sweep=_sweep_grouped_quantile):
            return {}
        import cupy as cp

        from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda_resident

        cols = []
        for c in eng_cols:
            a = np.asarray(fe_column_values(eng_X, c), dtype=_crit_np_dtype())
            if not np.isfinite(a).all():
                continue
            # at most n_bins distinct values (integer or not): the host cuts at float32 quantiles, where an edge interpolated between two adjacent values can
            # round onto the upper one and merge them; the device's double interpolation keeps them apart (a 6-valued group broadcast: MI 1.6e-5 vs 3.7e-5),
            # so such columns stay on the host. The distinct count stops at the first value beyond ``n_bins`` (no sort, no full pass for a continuous column).
            if has_few_distinct(a, n_bins):
                continue
            cols.append(c)
        if not cols:
            return {}
        _, y_dense = np.unique(y_bin, return_inverse=True)  # the kernel indexes classes from 0: sparse or negative integer labels would write out of range
        n_cls = int(y_dense.max()) + 1 if y_dense.size else 1
        yd = cp.asarray(np.ascontiguousarray(y_dense, dtype=np.int64))
        from ._device_blocks import first_block, run_column_blocks

        def score_block(lo: int, hi: int) -> np.ndarray:
            """Plug-in MI of ``cols[lo:hi]`` on the device."""
            Xd = cp.asarray(np.ascontiguousarray(eng_X[cols[lo:hi]].to_numpy(dtype=_crit_np_dtype())))
            mi = _plugin_mi_classif_batch_cuda_resident(Xd, yd, int(n_bins), y_min=0, n_classes=n_cls, keep_dtype=True)
            return np.asarray(mi, dtype=np.float64)  # Intentional float64: MI statistic

        # the batch needs about 9 bytes per cell beyond the upload (sort keys and ranks), so the block is sized from the room under the pool, and a block that still runs out is halved
        block = first_block(cp, len(eng_X), len(cols), 8, 3)
        out = dict(zip(cols, np.concatenate(run_column_blocks(cp, len(cols), block, score_block)).tolist()))
        return out
    except Exception as exc:
        log_throttle(logger, "_grouped_quantile_fe.except_646", logging.WARNING, "grouped-quantile device MI not used (%s: %s); host binner", type(exc).__name__, exc)
        return {}


def _prebinned_codes(frame: pd.DataFrame, cols: list, n_bins: int) -> dict:
    """``{column: int64 codes}`` of the all-finite float32 columns of ``frame`` among ``cols``, binned in column blocks by the batched quantile-codes kernel (device for a large block, the njit kernel otherwise).

    The partition is the one of the per-column host binner (``np.quantile`` at the deduplicated edges, upper-bound search; a column with at most ``n_bins`` distinct values takes level codes), which is all
    the G-test reads; a column with a non-finite value, at most ``n_bins`` distinct values or another dtype is left out and the caller bins it itself."""
    from ._quantile_codes_gpu import quantile_codes_block_auto

    if _crit_np_dtype() != np.float32:
        return {}
    keep, arrs = [], []
    for c in cols:
        a = np.asarray(fe_column_values(frame, c), dtype=np.float32)
        # a column with at most n_bins distinct values stays on the host binner: its float32 quantile edges can merge two adjacent levels, which the kernel's exact level codes do not
        if a.size and np.isfinite(a).all() and not has_few_distinct(a, n_bins):
            keep.append(c)
            arrs.append(a)
    out: dict = {}
    step = max(1, (256 << 20) // max(1, len(frame) * 4))
    for i in range(0, len(keep), step):
        v = np.ascontiguousarray(np.stack(arrs[i : i + step]))
        codes = np.empty(v.shape, dtype=np.int16)
        nx = np.empty(v.shape[0], dtype=np.int64)
        quantile_codes_block_auto(v, int(n_bins), codes, nx)
        out.update({c: codes[j].astype(np.int64) for j, c in enumerate(keep[i : i + step])})
    return out


def _p_added_by_column(eng_X: pd.DataFrame, raw_X: pd.DataFrame, y_bin: np.ndarray, eng_to_source: dict, bin_one: Callable[[np.ndarray], np.ndarray], n_bins: int = 10) -> dict:
    """``{column: p-value}`` that the column carries information about y beyond its own source column (G-test of ``CMI(column; y | source)``, see ``_added_information_gate``).

    NaN for a column whose source is not in ``raw_X`` or whose table is too sparse to test."""
    eng_pre = _prebinned_codes(eng_X, list(eng_X.columns), n_bins)
    source_codes: dict = _prebinned_codes(raw_X, sorted({s for s in eng_to_source.values() if s in raw_X.columns}), n_bins)
    from ._added_information_gate import _dense_codes

    y_dense = _dense_codes(y_bin)  # the target is the same for every candidate
    source_dense: dict = {}

    def codes_of(col: str) -> "np.ndarray | None":
        """The bin codes of one column (the source's codes are binned once and shared by its columns); None when its source is not in ``raw_X``."""
        src = eng_to_source.get(col)
        if src not in raw_X.columns:
            return None
        if src not in source_codes:
            source_codes[src] = bin_one(raw_X[src].to_numpy())
        if src not in source_dense:
            source_dense[src] = _dense_codes(source_codes[src])  # a race between two pool threads only repeats the same renumbering
        return eng_pre[col] if col in eng_pre else bin_one(eng_X[col].to_numpy())

    cols = list(eng_X.columns)
    if not cols:
        return {}
    coded = dict(zip(cols, _bin_columns_pooled(codes_of, cols)))
    result = {c: float("nan") for c in cols}
    by_source: dict = {}
    for c in cols:
        if coded[c] is not None:
            by_source.setdefault(eng_to_source[c], []).append(c)
    from ._added_information_gpu import added_information_p_multi

    sources = list(by_source.items())
    # the candidates of every source go to the device together (one launch per block, one read); each source keeps its own table dimension
    p_by_source = added_information_p_multi([([coded[c] for c in members], source_codes[src], source_dense[src]) for src, members in sources], y_bin, y_dense=y_dense)
    for (_src, members), ps in zip(sources, p_by_source):
        result.update(zip(members, ps))
    return result


def score_grouped_quantile_by_mi_uplift(
    raw_X: pd.DataFrame,
    eng_X: pd.DataFrame,
    y: np.ndarray,
    *,
    n_bins: int = 10,
    eng_to_source: Optional[dict] = None,
) -> pd.DataFrame:
    """Rank engineered distributional columns by ``MI(col; y)`` and gate by
    uplift over the source num_col's own marginal ``MI(num_col; y)``.

    Reuses the Layer 19 plug-in MI estimator (``_plug_in_mi``) with
    quantile-binning of continuous engineered columns. Returns a frame sorted
    by ``mi`` descending with ``[engineered_col, source_col, mi, source_mi,
    uplift]``.
    """
    from ._adaptive_nbins import _plug_in_mi

    if eng_X.shape[1] == 0:
        return pd.DataFrame(columns=["engineered_col", "source_col", "mi", "source_mi", "uplift"])
    y_arr = np.asarray(y)
    if not np.issubdtype(y_arr.dtype, np.integer):
        from ._grouped_agg_fe import _dense_target_codes

        y_arr = _dense_target_codes(y_arr)
    y_bin = y_arr.astype(np.int64)

    def _bin(arr: np.ndarray) -> np.ndarray:
        """Quantile-bin (or pass through as-is if already low-cardinality integer-valued) a column into ``n_bins`` int codes for the plug-in MI estimator."""
        a = np.asarray(arr, dtype=_crit_np_dtype())
        # Compute the finite mask + finite subset ONCE (the original recomputed
        # np.isfinite(a) 4x and a[np.isfinite(a)] 3x). All-finite columns skip
        # the gather entirely. Bit-identical; ~1.18x at the L88 call volume.
        fin = np.isfinite(a)
        all_finite = fin.all()
        a_fin = a if all_finite else a[fin]
        # Integer-valued bin index columns (target_aware_bin) are used as-is.
        # The integer-valued test is one pass and fails at once on a continuous column; the sort inside np.unique ran for every column first and only then the cheap test
        if a_fin.size and np.all(a_fin == np.round(a_fin)) and np.unique(a_fin).size <= n_bins:
            if all_finite:
                out = a
            else:
                out = a.copy()
                out[~fin] = 0.0
            _, codes = np.unique(out, return_inverse=True)
            return codes.astype(np.int64)
        q = np.quantile(a_fin, np.linspace(0, 1, n_bins + 1)) if a_fin.size else np.array([0.0, 1.0])
        q = np.unique(q)
        if q.size < 2:
            return np.zeros(a.shape, dtype=np.int64)
        codes = np.searchsorted(q[1:-1], a, side="right")
        if not all_finite:
            codes[~fin] = 0
        return codes.astype(np.int64)

    eng_to_source = eng_to_source or {}
    source_mi_cache: dict[str, float] = {}

    def _source_mi(col: Optional[str]) -> float:
        """Cached ``MI(source_col; y)`` lookup, used as the baseline an engineered column must beat (the uplift gate)."""
        if not col:
            return 0.0  # no single source: nothing to be redundant against
        if col not in raw_X.columns:
            # Unknown, not zero: a 0.0 baseline made ``uplift = mi - 0`` clear the gate for any candidate whose named
            # source is missing from raw_X, bypassing the redundancy-vs-source check. NaN fails ``>=``.
            return float("nan")
        if col in source_mi_cache:
            return source_mi_cache[col]
        mi = _plug_in_mi(_bin(raw_X[col].to_numpy()), y_bin)
        source_mi_cache[col] = float(mi)
        return float(mi)

    eng_cols = list(eng_X.columns)
    # Binning and the plug-in MI of one column are independent of the other columns: both run in the pool worker, so the MI is not a serial tail behind the binning.
    device_mi = _grouped_quantile_mi_device(eng_X, eng_cols, y_bin, n_bins)
    host_cols = [c for c in eng_cols if c not in device_mi]
    host_mi = dict(zip(host_cols, _bin_columns_pooled(lambda c: float(_plug_in_mi(_bin(eng_X[c].to_numpy()), y_bin)), host_cols))) if host_cols else {}
    eng_mis = [device_mi[c] if c in device_mi else host_mi[c] for c in eng_cols]

    p_added = _p_added_by_column(eng_X, raw_X, y_bin, eng_to_source, _bin, n_bins)
    rows = []
    for col, mi in zip(eng_cols, eng_mis):
        src = eng_to_source.get(col)
        smi = _source_mi(src)
        rows.append({
            "engineered_col": col,
            "source_col": src,
            "mi": mi,
            "source_mi": smi,
            "uplift": mi - smi,
            "p_added": p_added.get(col, float("nan")),
        })
    out = pd.DataFrame(rows)
    return out.sort_values("mi", ascending=False, kind="mergesort").reset_index(drop=True)

# ---------------------------------------------------------------------------
# Auto-detection helpers (shared shape with Layer 87)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# End-to-end pipeline with MI uplift gate
# ---------------------------------------------------------------------------

def _grouped_quantile_block_cols(X: pd.DataFrame, group_cols, num_cols) -> "int | None":
    """Numeric columns per block when the full grouped-quantile candidate frame (3 per group and numeric column) would take more than a quarter of the
    available host memory (``MLFRAME_GROUPED_QUANTILE_BLOCK_COLS`` forces a size), else ``None``."""
    import os

    forced = os.environ.get("MLFRAME_GROUPED_QUANTILE_BLOCK_COLS", "").strip()
    if forced.isdigit() and int(forced) > 0:
        return int(forced)
    per_num = len(X) * 3 * 4 * 3  # three float32 candidates, held as the dict, the frame block and a copy
    try:
        budget = host_memory()[0] // 4
    except Exception as exc:
        log_throttle(logger, "_grouped_quantile_fe.except_769", logging.INFO, "grouped quantile blocks: available RAM unreadable (%r); one block", exc)
        return None
    if len(group_cols) * len(num_cols) * per_num <= budget:
        return None
    return max(1, budget // max(1, per_num))


def _hybrid_grouped_quantile_in_blocks(X, y, group_cols, num_cols, quantiles, block, *, top_k, n_bins_mi, min_mi, min_uplift, alpha):
    """:func:`hybrid_grouped_quantile_fe` (no target-aware bins) with the candidates generated and scored block by block (group column, then numeric columns):
    each candidate's MI and uplift depend only on it and its source, the blocks run in the one-frame candidate order and the stable sort is repeated, so the
    scores table is the one-frame one. Only the winners' (group, numeric) pairs are generated again, for their columns and recipes."""
    parts = []
    for g in group_cols:
        cur = [c for c in num_cols if c != g]
        for i in range(0, len(cur), int(block)):
            enc, rec = generate_grouped_quantile_features(X, [g], cur[i : i + int(block)], quantiles=quantiles)
            if enc.empty:
                continue
            parts.append(score_grouped_quantile_by_mi_uplift(X, enc, y, n_bins=n_bins_mi, eng_to_source={nm: rec[nm]["num_col"] for nm in enc.columns}))
            del enc, rec
    if not parts:
        return X, [], [], pd.DataFrame()
    scores = pd.concat(parts, ignore_index=True).sort_values("mi", ascending=False, kind="mergesort").reset_index(drop=True)
    keep = scores[(scores["mi"] >= float(min_mi)) & (scores["uplift"] >= float(min_uplift)) & passes_added_information(scores, alpha)]
    winners = list(keep["engineered_col"].head(int(top_k)))
    if not winners:
        return X, [], [], scores
    from .engineered_recipes import build_grouped_quantile_recipe

    cols: dict = {}
    recipes_by_name: dict = {}
    for g in group_cols:
        for num in [c for c in num_cols if c != g]:
            names = [engineered_name_grouped_pctrank(num, g), engineered_name_grouped_iqr(num, g), engineered_name_grouped_p90p10(num, g)]
            if not any(nm in winners for nm in names):
                continue
            enc, rec = generate_grouped_quantile_features(X, [g], [num], quantiles=quantiles)
            for nm in names:
                if nm in winners and nm in enc.columns:
                    cols[nm] = enc[nm]
                    recipes_by_name[nm] = rec[nm]
    winners = [w for w in winners if w in cols]
    from ._fe_frame_ops import fe_frame_from_columns

    X_aug = pd.concat([X, fe_frame_from_columns({w: np.asarray(cols[w]) for w in winners}, X.index)], axis=1)
    recipes = [build_grouped_quantile_recipe(name=w, **recipes_by_name[w]) for w in winners]
    return X_aug, winners, recipes, scores


def hybrid_grouped_quantile_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    group_cols: Optional[Sequence[str]] = None,
    num_cols: Optional[Sequence[str]] = None,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    target_aware: bool = False,
    n_bins: int = 5,
    top_k: int = 8,
    n_bins_mi: int = 10,
    min_mi: float = 1e-4,
    min_uplift: float = 0.0,
    alpha: Optional[float] = 0.05,
    n_folds: int = 5,
    random_state: int = 0,
) -> tuple[pd.DataFrame, list[str], list[EngineeredRecipe], pd.DataFrame]:
    """End-to-end per-group quantile / histogram FE pipeline.

    1. Auto-detect ``group_cols`` / ``num_cols`` when not supplied.
    2. Materialise per-group percentile-rank + IQR / p90-p10 spread; when
       ``target_aware`` also the OOF supervised per-group bin index.
    3. Score by ``MI(col; y)`` and gate by uplift over the source num_col
       marginal MI; keep the top ``top_k`` survivors.
    4. Append survivors to X; return ``(X_aug, appended, recipes, scores)``.

    ``y`` is consumed only by the MI gate and (when ``target_aware``) by the
    OOF bin fit; the persisted recipes carry no ``y`` reference, so transform()
    replay is leakage-free.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"hybrid_grouped_quantile_fe: X must be a pandas DataFrame; got " f"{type(X).__name__}")
    if group_cols is None or len(group_cols) == 0:
        group_cols = auto_detect_group_cols(X, caller="grouped_quantile")
    else:
        group_cols = [c for c in group_cols if c in X.columns]
    if not group_cols:
        return X, [], [], pd.DataFrame()
    if num_cols is None or len(num_cols) == 0:
        num_cols = _auto_detect_num_cols(X, group_cols)
    else:
        num_cols = [c for c in num_cols if c in X.columns]
    if not num_cols:
        return X, [], [], pd.DataFrame()

    _blocks = None if target_aware else _grouped_quantile_block_cols(X, group_cols, num_cols)
    if _blocks is not None:
        # the whole candidate frame would not fit the host budget (384 candidates x 1M rows = 1.4 GiB in one block): score in blocks, regenerate the winners
        blocked: tuple[pd.DataFrame, list[str], list[EngineeredRecipe], pd.DataFrame] = _hybrid_grouped_quantile_in_blocks(
            X, y, group_cols, num_cols, quantiles, _blocks, top_k=top_k, n_bins_mi=n_bins_mi, min_mi=min_mi, min_uplift=min_uplift, alpha=alpha
        )
        return blocked
    enc_df, raw_recipes = generate_grouped_quantile_features(
        X, group_cols, num_cols, quantiles=quantiles,
    )
    if target_aware:
        tab_df, tab_recipes = generate_target_aware_group_bins(
            X, y, group_cols, num_cols, n_bins=n_bins,
            n_folds=n_folds, random_state=random_state,
        )
        if not tab_df.empty:
            enc_df = pd.concat([enc_df, tab_df], axis=1)
            raw_recipes.update(tab_recipes)
    if enc_df.empty:
        return X, [], [], pd.DataFrame()

    eng_to_source = {name: raw_recipes[name]["num_col"] for name in enc_df.columns}
    scores = score_grouped_quantile_by_mi_uplift(
        X, enc_df, y, n_bins=n_bins_mi, eng_to_source=eng_to_source,
    )
    keep = scores[(scores["mi"] >= float(min_mi)) & (scores["uplift"] >= float(min_uplift)) & passes_added_information(scores, alpha)]
    winners = list(keep["engineered_col"].head(int(top_k)))
    if not winners:
        return X, [], [], scores

    from .engineered_recipes import (
        build_grouped_quantile_recipe,
        build_target_aware_group_bin_recipe,
    )

    X_aug = pd.concat([X, enc_df[winners]], axis=1)
    recipes = []
    for name in winners:
        payload = raw_recipes[name]
        if payload.get("op") == "target_aware_bin":
            recipes.append(build_target_aware_group_bin_recipe(name=name, **payload))
        else:
            recipes.append(build_grouped_quantile_recipe(name=name, **payload))
    return X_aug, winners, recipes, scores


from pyutilz.performance.kernel_tuning.registry import kernel_tuner as _kernel_tuner

from ._scorer_device_dispatch import remember_scorer_spec as _remember_scorer_spec
from ._scorer_device_dispatch import scorer_spec_kwargs as _scorer_spec_kwargs

_remember_scorer_spec("grouped_quantile", _kernel_tuner(**_scorer_spec_kwargs("grouped_quantile", _sweep_grouped_quantile)))
