"""Layer 95 PART B: PER-GROUP DISTRIBUTION-DISTANCE FE.

Extends Layer 88 (``_grouped_quantile_fe``: percentile-rank-within-group +
per-group spread). Where Layer 88 captures where a row sits WITHIN its own
group's distribution, this layer captures how far the row's GROUP is from the
GLOBAL (pooled) distribution - a group-anomaly detector broadcast to rows.

For each ``(group_col, num_col)`` three distance features:

* ``gzdist``  - group-level z: ``(group_mean - global_mean) / global_std``.
  How many global-scale standard deviations the group's centre sits from the
  pooled centre. Recovers a target that depends on whether a row belongs to a
  group whose typical value is unusual relative to everyone else.
* ``gkldist`` - per-group KL divergence ``KL(P_group || P_global)`` over a
  fixed global histogram binning, broadcast to every row in the group. The
  information-theoretic distance between the group's value distribution and the
  global one - catches shape anomalies (a group whose values cluster in a
  region the global distribution rarely visits) that a mean-shift z misses.
* ``gwdist``  - per-group Wasserstein-1 (earth-mover) distance between the
  group's empirical distribution and the global one, broadcast to rows. A
  metric-aware distance (sensitive to HOW FAR the mass moved, not just bin
  overlap), complementary to KL.

Captures GROUP-ANOMALY signals: rows that sit in atypical groups get flagged,
independent of the row's own within-group position (orthogonal to Layer 88).

The IT enhancement (MI gate)
----------------------------
``hybrid_group_distance_fe`` reuses Layer 88's plug-in MI-uplift gate
(``score_grouped_quantile_by_mi_uplift``): each engineered column is ranked by
``MI(col; y)`` and kept only when it clears a minimum MI and beats the source
num_col's own marginal MI. A group-distance feature on a column whose group
structure carries no y-signal lands at near-zero MI and is dropped.

Leakage safety (CRITICAL)
-------------------------
Recipes store ONLY per-group distance scalars + the pooled-global fallback,
all computed on TRAIN. Replay reads only X (maps each row's group key through
the stored lookup; unseen groups fall back to the global value). No ``y``
reference is captured - transform() is leakage-free by construction.

NOT wired into ``MRMR.fit`` by default - opt-in via
``fe_group_distance_enable=True``.
"""
from __future__ import annotations

import functools
import os
import logging

from mlframe.utils.log_throttle import log_throttle
from typing import Optional, Sequence

from ._added_information_gate import passes_added_information

import numpy as np
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
import pandas as pd

try:
    from numba import njit, prange
    _HAVE_NUMBA = True
except ImportError:  # numba is an optional dep; fall back to scipy below.
    _HAVE_NUMBA = False

from ._grouped_coerce_shared import auto_detect_group_cols, auto_detect_num_cols_plain as _auto_detect_num_cols, broadcast_lookup as _broadcast_lookup
from ._internals import group_key_strings, stable_argsort_codes
from ._numba_utils_shared import radix_order_f64
from typing import TYPE_CHECKING
from mlframe._numba_parallel_guard import parallel_kernel_entry
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

__all__ = [
    "engineered_name_group_zdist",
    "engineered_name_group_kl",
    "engineered_name_group_wasserstein",
    "generate_group_distance_features",
    "apply_group_distance",
    "hybrid_group_distance_fe",
]

# Minimum per-group sample size to trust a per-group distribution distance;
# smaller groups fall back to 0 (no measurable distance from global).
_MIN_GROUP_SIZE = 8
# Fixed number of global histogram bins for the KL / Wasserstein distances.
_DIST_NBINS = 20
# Laplace smoothing for the KL histogram so an empty group bin doesn't make
# KL blow up to +inf.
_KL_EPS = 1e-9

_VALID_DISTANCE_TYPES = ("zdist", "kl", "wasserstein")

def engineered_name_group_zdist(num_col: str, group_col: str) -> str:
    """Canonical name for the per-row z-scored-distance-from-group-mean feature of ``num_col`` within ``group_col``."""
    return f"gzdist({num_col}|{group_col})"

def engineered_name_group_kl(num_col: str, group_col: str) -> str:
    """Canonical name for the KL-divergence-from-global-histogram feature of ``num_col`` within ``group_col``."""
    return f"gkldist({num_col}|{group_col})"

def engineered_name_group_wasserstein(num_col: str, group_col: str) -> str:
    """Canonical name for the 1-D Wasserstein-distance-from-global-distribution feature of ``num_col`` within ``group_col``."""
    return f"gwdist({num_col}|{group_col})"

def _kl_divergence(group_vals: np.ndarray, global_edges: np.ndarray, global_hist: np.ndarray) -> float:
    """``KL(P_group || P_global)`` over the fixed global bin edges. Both
    histograms Laplace-smoothed + renormalised so an empty bin never produces
    a division-by-zero / +inf term."""
    if group_vals.size == 0 or global_edges.size < 2:
        return 0.0
    g_counts, _ = np.histogram(group_vals, bins=global_edges)
    p = g_counts.astype(np.float64) + _KL_EPS  # Intentional float64: accumulator or output buffer; statistic at float64
    p /= p.sum()
    q = global_hist.astype(np.float64) + _KL_EPS  # Intentional float64: KL divergence statistic input
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))

def _global_bin_index(x: np.ndarray, global_edges: np.ndarray) -> np.ndarray:
    """Bin of every row of ``x`` on the fixed global edges, as ``np.histogram`` assigns it (left-closed bins, the last one closed on the right); ``-1`` for a non-finite row.

    Computed once per numeric column so each group's histogram is one ``bincount`` of its rows' bins instead of an ``np.histogram`` call per group."""
    n_bins = global_edges.size - 1
    idx = np.full(x.shape, -1, dtype=np.int64)
    finite = np.isfinite(x)
    v = x[finite]
    b = np.searchsorted(global_edges, v, side="right") - 1
    b[v == global_edges[-1]] = n_bins - 1
    inside = (b >= 0) & (b < n_bins)
    b[~inside] = -1
    idx[finite] = b
    return idx


def _kl_from_bin_counts(g_counts: np.ndarray, global_hist: np.ndarray) -> float:
    """``KL(P_group || P_global)`` from the group's per-bin counts: the arithmetic of ``_kl_divergence`` after its histogram."""
    p = g_counts.astype(np.float64) + _KL_EPS  # Intentional float64: accumulator or output buffer; statistic at float64
    p /= p.sum()
    q = global_hist.astype(np.float64) + _KL_EPS  # Intentional float64: KL divergence statistic input
    q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


if _HAVE_NUMBA:

    @njit(cache=True, nogil=True)
    def _wasserstein1_sorted_kernel(u_sorted, v_sorted) -> float:
        """Exact Wasserstein-1 between two PRE-SORTED empirical distributions in
        O(nu + nv). Reproduces ``scipy.stats._cdf_distance(p=1)``: the integral of
        ``|CDF_u - CDF_v|`` over the merged support. A two-pointer merge tracks the
        running counts ``i`` / ``j`` consumed from each side, which equal
        ``searchsorted(prev, 'right')`` of u / v at every step - so no per-step
        searchsorted and, crucially, no re-sort of the (already-sorted) global array
        that scipy would redo on every group call.
        """
        nu = u_sorted.size
        nv = v_sorted.size
        if nu == 0 or nv == 0:
            return 0.0
        i = 0
        j = 0
        prev = u_sorted[0] if u_sorted[0] <= v_sorted[0] else v_sorted[0]
        total = 0.0
        nu_f = float(nu)
        nv_f = float(nv)
        while i < nu or j < nv:
            take_u = i < nu and (j >= nv or u_sorted[i] <= v_sorted[j])
            cur = u_sorted[i] if take_u else v_sorted[j]
            if cur != prev:
                d = float(i) / nu_f - float(j) / nv_f
                if d < 0.0:
                    d = -d
                total += d * (cur - prev)
                prev = cur
            if take_u:
                i += 1
            else:
                j += 1
        return total

if _HAVE_NUMBA:

    @njit(cache=True, nogil=True, parallel=True)
    def _wasserstein1_groups_kernel(vals, offsets, global_sorted, out) -> None:
        """``out[g]`` = Wasserstein-1 between ``vals[offsets[g]:offsets[g + 1]]`` (one group's values, sorted) and ``global_sorted``, every group in parallel."""
        for g in prange(offsets.size - 1):
            out[g] = _wasserstein1_sorted_kernel(vals[offsets[g] : offsets[g + 1]], global_sorted)


def _wasserstein1_all_groups(x: np.ndarray, fin_order: np.ndarray, gid: np.ndarray, n_groups: int, global_sorted: np.ndarray) -> np.ndarray:
    """Wasserstein-1 of every group against ``global_sorted`` in one parallel call: the finite values in ascending order (``fin_order``, one argsort of the
    column shared by every group column) are stable-sorted by group id, so each group's values come out contiguous and sorted, the same values the per-group
    ``np.sort`` gives (the W1 integral depends only on the sorted multiset)."""
    with parallel_kernel_entry():
        gsorted = gid[fin_order]
        perm = stable_argsort_codes(gsorted, n_groups)
        vals = np.ascontiguousarray(x[fin_order][perm], dtype=np.float64)  # Intentional float64: KS statistic sorted operand, as the per-group path casts it
        offsets = np.zeros(n_groups + 1, dtype=np.int64)
        np.cumsum(np.bincount(gsorted, minlength=n_groups), out=offsets[1:])
        out = np.zeros(n_groups, dtype=np.float64)  # Intentional float64: KS statistic
        _wasserstein1_groups_kernel(vals, offsets, np.ascontiguousarray(global_sorted, dtype=np.float64), out)  # Intentional float64: sorted operand
        return out


def _group_bin_counts(bin_idx: np.ndarray, group_rows: dict, n_bins: int) -> np.ndarray:
    """``(groups, n_bins)`` per-bin counts of the rows of every group, the rows outside the global bins (index -1) left out."""
    counts = np.zeros((len(group_rows), n_bins), dtype=np.int64)
    for gi, rows in enumerate(group_rows.values()):
        rb = bin_idx[rows]
        counts[gi] = np.bincount(rb[rb >= 0], minlength=n_bins)
    return counts


def _wasserstein1(group_vals: np.ndarray, global_sorted: np.ndarray) -> float:
    """Wasserstein-1 (earth-mover) distance between the group's empirical
    distribution and the global one, via the integral of |CDF_group - CDF_global|.

    ``global_sorted`` is already sorted by the caller (a per-num_col invariant);
    the njit merge kernel exploits that to compute the exact scipy integral in
    linear time instead of re-sorting the global array per group. Falls back to
    ``scipy.stats.wasserstein_distance`` when numba is unavailable, and to a
    pure-numpy quantile grid when scipy is also missing."""
    if group_vals.size == 0 or global_sorted.size == 0:
        return 0.0
    if _HAVE_NUMBA:
        return float(
            _wasserstein1_sorted_kernel(
                np.sort(np.ascontiguousarray(group_vals, dtype=np.float64)),  # Intentional float64: KS statistic sorted operand
                np.ascontiguousarray(global_sorted, dtype=np.float64),  # Intentional float64: KS statistic sorted operand
            )
        )
    try:
        from scipy.stats import wasserstein_distance
    except ImportError as e:
        # scipy genuinely absent is a permanent host property and an expected deployment; the approximation
        # below is the intended answer there, so it stays at debug.
        logger.debug("scipy not installed (%s); using the pure-numpy quantile approximation of Wasserstein-1.", e)
        return _wasserstein_quantile_approx(group_vals, global_sorted)
    try:
        return float(wasserstein_distance(group_vals, global_sorted))
    except Exception as e:
        # A RUNTIME failure of an installed scipy is different in kind: the fallback is a 101-point quantile
        # approximation, so it produces DIFFERENT feature values -- not a slower route to the same ones -- and
        # those values feed selection. Silently mixing two estimators across rows of the same feature is what
        # makes this worth a warning rather than a debug line.
        log_throttle(
            logger,
            "group_distance_wasserstein_runtime_failure",
            logging.WARNING,
            "scipy.stats.wasserstein_distance failed at runtime (%s: %s); this feature falls back to a 101-point "
            "quantile APPROXIMATION, which yields different values than the exact statistic for the affected rows.",
            type(e).__name__,
            e,
        )
    return _wasserstein_quantile_approx(group_vals, global_sorted)

def _wasserstein_quantile_approx(group_vals, global_sorted) -> float:
    """Wasserstein-1 approximated as the mean |Q_group(u) - Q_global(u)| over a fixed 101-point quantile grid.

    Exact Wasserstein-1 in 1-D is the integral of the inverse-CDF difference; this discretises that integral, so
    it agrees with ``scipy.stats.wasserstein_distance`` only up to the grid resolution.
    """
    u = np.linspace(0.0, 1.0, 101)
    qg = np.quantile(group_vals, u)
    qglob = np.quantile(global_sorted, u)
    return float(np.mean(np.abs(qg - qglob)))

def _group_distance_global_stats(X: pd.DataFrame, num_col: str) -> tuple:
    """The column's global mean / std / histogram / sorted values and the global-histogram bin of every row (they depend on the column only)."""
    x = np.asarray(X[num_col].to_numpy(), dtype=_crit_np_dtype())
    finite_all = x[np.isfinite(x)]
    if finite_all.size == 0:
        global_mean = 0.0
        global_std = 1.0
        global_edges = np.array([0.0, 1.0], dtype=np.float64)  # Intentional float64: empty global-edge vector keeps the float64 contract
        global_hist = np.array([1.0], dtype=np.float64)  # Intentional float64: global histogram statistic
        global_sorted = np.array([], dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    else:
        global_mean = float(np.mean(finite_all))
        _std = float(np.std(finite_all))
        global_std = _std if _std > 0.0 else 1.0
        lo, hi = float(finite_all.min()), float(finite_all.max())
        if hi <= lo:
            hi = lo + 1.0
        global_edges = np.linspace(lo, hi, _DIST_NBINS + 1)
        global_sorted = np.sort(finite_all)
        # the histogram from the sorted column: bins are [edge_i, edge_i+1) and the last one is closed, as in np.histogram, which would sort the column again
        _cuts = np.searchsorted(global_sorted, global_edges, side="left")
        _cuts[-1] = np.searchsorted(global_sorted, global_edges[-1], side="right")
        global_hist = np.diff(_cuts).astype(np.float64)  # Intentional float64: global histogram statistic
    bin_idx = _global_bin_index(x, global_edges) if global_edges.size >= 2 else None
    return (x, global_mean, global_std, global_edges, global_hist, global_sorted, bin_idx)


def _group_stats_on_device(group_col: str, per_group: dict, pairs: list, global_stats: dict, n: int) -> "dict | None":
    """``{num_col: (count, sum, hist, w1)}`` of every numeric column paired with ``group_col``, from one device call; ``None`` when the tuner or the block says host."""
    from ._group_distance_gpu import group_stats_device, use_device

    if not use_device(n):
        return None
    cols = list(dict.fromkeys(c for g, c in pairs if g == group_col and global_stats[c][6] is not None and global_stats[c][5].size and global_stats[c][0].dtype == np.float32))
    if not cols:
        log_throttle(
            logger, "group_distance.device_no_float32_cols", logging.WARNING,
            "group %r: the tuner chose the device for %d rows but no paired numeric column is a float32 column with a global sample; the host loop computes the statistics",
            group_col, n,
        )
        return None
    _g_keys, rows_by_group = per_group[group_col]
    gid = np.empty(n, dtype=np.int32)
    for gi, rows in enumerate(rows_by_group.values()):
        gid[rows] = gi
    got = group_stats_device(gid, len(rows_by_group), np.stack([global_stats[c][0] for c in cols]), np.stack([global_stats[c][6] for c in cols]), [global_stats[c][5] for c in cols], _DIST_NBINS)
    if got is None:
        return None
    return {c: (got[0][i], got[1][i], got[2][i], got[3][i]) for i, c in enumerate(cols)}


class _DeviceStatsCache:
    """The device statistics of each group column, computed on the first request (under a lock: the pair workers share it) and kept for the rest of the call."""

    def __init__(self, per_group: dict, pairs: list, n: int) -> None:
        self._args = (per_group, pairs, n)
        self._lock = __import__("threading").Lock()
        self._by_group: dict = {}

    def get(self, group_col: str, num_col: str, global_stats: dict) -> "tuple | None":
        """``(count, sum, hist, w1)`` per group of the pair, or ``None`` when the host loop computes the pair."""
        with self._lock:
            if group_col not in self._by_group:
                per_group, pairs, n = self._args
                self._by_group[group_col] = _group_stats_on_device(group_col, per_group, pairs, global_stats, n)
            found = self._by_group[group_col]
        return None if found is None else found.get(num_col)


def _lookups_from_device(dev: tuple, gi: int, key: str, global_mean: float, global_std: float, global_hist: np.ndarray, z_lookup: dict, kl_lookup: dict, w_lookup: dict) -> None:
    """Fill the z / KL / Wasserstein lookups of group ``key`` (number ``gi``) from the device tables, with the host loop's minimum-size rule."""
    d_cnt, d_sum, d_hist, d_w1 = dev
    if int(d_cnt[gi]) >= _MIN_GROUP_SIZE:
        z_lookup[key] = float((float(d_sum[gi]) / int(d_cnt[gi]) - global_mean) / global_std)
        kl_lookup[key] = _kl_from_bin_counts(d_hist[gi], global_hist)
        w_lookup[key] = float(d_w1[gi])
    else:
        z_lookup[key] = kl_lookup[key] = w_lookup[key] = 0.0


def _w1_all_groups(x, group_rows: dict, global_sorted, num_col: str, fin_order: dict, order_lock) -> "np.ndarray | None":
    """Wasserstein-1 of every group against the global column in one batch call, or ``None`` when the batch path is off (no numba, empty column, env switch)."""
    if not (_HAVE_NUMBA and global_sorted.size and os.environ.get("MLFRAME_GROUP_DISTANCE_W1_BATCH", "1").strip() != "0"):
        return None
    # one parallel W1 call for every group of the pair instead of a sort + merge per group; the output is identical. Alone it tied the per-group
    # path (100k rows x 5 group x 20 numeric columns: 0.94-0.97 s vs 0.96 s), but in a full fit the per-group sorts compete with the
    # other FE stages for the cores: warm all-families 100k x 100 fits, one process, 80.8 / 93.6 s batched against 84.4 s (seed 10) and
    # 101.4-102.6 s (seed 11, earlier runs; one outlier at 146.7 s) per group. MLFRAME_GROUP_DISTANCE_W1_BATCH=0 turns it off.
    gid = np.empty(x.size, dtype=np.int64)
    for gi, rows in enumerate(group_rows.values()):
        gid[rows] = gi
    with order_lock:
        order = fin_order.get(num_col)
    if order is None:
        # the finite rows in ascending value order, ties in row order: a radix order of the finite values (3x a stable comparison argsort, NaN and inf never enter it)
        finite_rows = np.flatnonzero(np.isfinite(x))
        order = finite_rows[radix_order_f64(np.ascontiguousarray(x[finite_rows], dtype=np.float64))]  # Intentional float64: radix_order_f64 takes float64 keys
        with order_lock:
            fin_order[num_col] = order
    from ._group_distance_fe_ktc import wasserstein1_groups_auto

    w_all = wasserstein1_groups_auto(x, gid, len(group_rows), global_sorted, order)
    return w_all


@fe_timed("group_distance")
def generate_group_distance_features(
    X: pd.DataFrame,
    group_cols: Sequence[str],
    num_cols: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Compute per-(group_col, num_col) group-level z / KL / Wasserstein-1
    distance from the global distribution, broadcast to rows.

    Returns ``(enc_df, raw_recipes)`` where ``raw_recipes[name]`` is the kwargs
    payload for :func:`apply_group_distance` (and the recipe builder). Each
    payload stores the per-group distance scalar lookup + the global fallback;
    replay reads only X (no ``y`` reference), so transform() is leakage-free.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"generate_group_distance_features: X must be a pandas DataFrame; " f"got {type(X).__name__}")
    group_cols = [c for c in group_cols if c in X.columns]
    encoded: dict[str, np.ndarray] = {}
    raw_recipes: dict[str, dict] = {}
    if not group_cols:
        return pd.DataFrame(index=X.index), raw_recipes

    # x / global_mean / global_std / global_edges / global_hist / global_sorted depend only on num_col (not
    # group_col), including an O(n log n) sort for global_sorted; memoize per num_col so they're computed once
    # and reused across every group_col instead of recomputed on each pass through the outer loop.
    n = len(X)
    # Phase 1: the keys and row indices of every group column, and the (group, numeric) pairs in the order the serial loops visited them.
    per_group: dict = {}
    pairs: list = []
    for group_col in group_cols:
        g_keys = group_key_strings(X[group_col])
        # Row indices per group key depend only on group_col; hoist once instead of rebuilding the groupby-of-arange for every num_col.
        group_rows: dict[str, np.ndarray] = {str(gv): idx.to_numpy() for gv, idx in pd.Series(np.arange(n)).groupby(g_keys, sort=False)}
        per_group[group_col] = (g_keys, group_rows)
        pairs.extend((group_col, c) for c in num_cols if c in X.columns and c != group_col and pd.api.types.is_numeric_dtype(X[c]))

    from concurrent.futures import ThreadPoolExecutor

    from ._adaptive_nbins import _resolve_edge_jobs

    _global_stats = functools.partial(_group_distance_global_stats, X)

    _fin_order: dict = {}  # num_col -> ascending order of its finite values, shared by every group column
    _ORDER_LOCK = __import__("threading").Lock()

    device_stats = _DeviceStatsCache(per_group, pairs, n)

    def _pair_columns(group_col: str, num_col: str) -> list:
        """``[(name, values, recipe)]`` of the z-distance, KL and Wasserstein columns of one (group, numeric) pair."""
        g_keys, group_rows = per_group[group_col]
        x, global_mean, global_std, global_edges, global_hist, global_sorted, _bin_idx = _global[num_col]
        dev = device_stats.get(group_col, num_col, _global)
        z_lookup: dict[str, float] = {}
        kl_lookup: dict[str, float] = {}
        w_lookup: dict[str, float] = {}
        w_all = None if dev is not None else _w1_all_groups(x, group_rows, global_sorted, num_col, _fin_order, _ORDER_LOCK)
        kl_all = None
        if dev is None and _bin_idx is not None:
            from ._group_distance_fe_ktc import kl_from_bin_counts_auto

            kl_all = kl_from_bin_counts_auto(_group_bin_counts(_bin_idx, group_rows, global_edges.size - 1), global_hist)
        for gi_key, (key, rows) in enumerate(group_rows.items()):
            if dev is not None:
                _lookups_from_device(dev, gi_key, key, global_mean, global_std, global_hist, z_lookup, kl_lookup, w_lookup)
                continue
            vals = x[rows]
            fin = vals[np.isfinite(vals)]
            if fin.size >= _MIN_GROUP_SIZE:
                z_lookup[key] = float((np.mean(fin) - global_mean) / global_std)
                if kl_all is None:
                    kl_lookup[key] = _kl_divergence(fin, global_edges, global_hist)
                else:
                    kl_lookup[key] = float(kl_all[gi_key])
                w_lookup[key] = float(w_all[gi_key]) if w_all is not None else _wasserstein1(fin, global_sorted)
            else:
                z_lookup[key] = 0.0
                kl_lookup[key] = 0.0
                w_lookup[key] = 0.0
        common = {
            "group_col": group_col,
            "num_col": num_col,
            "z_lookup": z_lookup,
            "kl_lookup": kl_lookup,
            "w_lookup": w_lookup,
            "global_mean": global_mean,
            "global_std": global_std,
        }
        return [
            (engineered_name_group_zdist(num_col, group_col), _broadcast_lookup(g_keys, z_lookup, 0.0), {**common, "distance_type": "zdist"}),
            (engineered_name_group_kl(num_col, group_col), _broadcast_lookup(g_keys, kl_lookup, 0.0), {**common, "distance_type": "kl"}),
            (engineered_name_group_wasserstein(num_col, group_col), _broadcast_lookup(g_keys, w_lookup, 0.0), {**common, "distance_type": "wasserstein"}),
        ]

    # The columns are independent: both phases run on the edge-jobs pool and the results are folded in the order of the serial loops.
    unique_cols = list(dict.fromkeys(c for _g, c in pairs))
    jobs = _resolve_edge_jobs(None, len(pairs))
    if jobs > 1 and len(pairs) > 3:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            _global = dict(zip(unique_cols, pool.map(_global_stats, unique_cols)))
            results = list(pool.map(lambda gp: _pair_columns(*gp), pairs))
    else:
        _global = {c: _global_stats(c) for c in unique_cols}
        results = [_pair_columns(g, c) for g, c in pairs]
    for found in results:
        for name, values, recipe in found:
            encoded[name] = values
            raw_recipes[name] = recipe

    enc_df = pd.DataFrame(encoded, index=X.index, copy=False)
    return enc_df, raw_recipes

def apply_group_distance(X_test: pd.DataFrame, recipe: dict) -> np.ndarray:
    """Replay one group-distance column from the stored recipe, reading only
    ``X_test``. ``distance_type`` selects the per-group scalar lookup
    (``zdist`` / ``kl`` / ``wasserstein``); each row maps its group key through
    the lookup. Unseen groups fall back to 0 (no measurable distance)."""
    if not isinstance(X_test, pd.DataFrame):
        raise TypeError(f"apply_group_distance: X_test must be a DataFrame; got " f"{type(X_test).__name__}")
    group_col = recipe["group_col"]
    distance_type = recipe.get("distance_type", "zdist")
    if group_col not in X_test.columns:
        raise KeyError(f"apply_group_distance: missing group column {group_col!r} from " f"X_test")
    g_keys = group_key_strings(X_test[group_col])
    if distance_type == "zdist":
        lookup = dict(recipe["z_lookup"])
    elif distance_type == "kl":
        lookup = dict(recipe["kl_lookup"])
    elif distance_type == "wasserstein":
        lookup = dict(recipe["w_lookup"])
    else:
        raise ValueError(f"apply_group_distance: unknown distance_type {distance_type!r}")
    return _broadcast_lookup(g_keys, lookup, 0.0)

# ---------------------------------------------------------------------------
# Recipe adapter consumed by engineered_recipes.apply_recipe
# ---------------------------------------------------------------------------

def _coerce_X(X, group_col: str, recipe_name: str) -> pd.DataFrame:
    """Normalize a recipe-replay input (pandas/polars DataFrame or structured ndarray) to a pandas frame exposing ``group_col``; raises TypeError for anything the recipe cannot replay against."""
    if isinstance(X, pd.DataFrame):
        return X
    try:
        import polars as _pl
        if isinstance(X, _pl.DataFrame):
            return pd.DataFrame({group_col: X[group_col].to_numpy()}, copy=False)
    except ImportError:
        pass
    if isinstance(X, np.ndarray) and X.dtype.names is not None:
        return pd.DataFrame({group_col: X[group_col]}, copy=False)
    raise TypeError(f"recipe '{recipe_name}': cannot extract {group_col!r} from X of type " f"{type(X).__name__}")

def _apply_group_distance_recipe(recipe, X) -> np.ndarray:
    """Adapter: pull the stored payload from ``recipe.extra`` and replay via
    :func:`apply_group_distance`."""
    group_col = str(recipe.extra["group_col"])
    X_view = _coerce_X(X, group_col, recipe.name)
    return apply_group_distance(
        X_view,
        {
            "group_col": group_col,
            "distance_type": str(recipe.extra.get("distance_type", "zdist")),
            "z_lookup": dict(recipe.extra.get("z_lookup", {})),
            "kl_lookup": dict(recipe.extra.get("kl_lookup", {})),
            "w_lookup": dict(recipe.extra.get("w_lookup", {})),
        },
    )

def build_group_distance_recipe(
    *, name: str, group_col: str, num_col: str, distance_type: str,
    z_lookup: dict, kl_lookup: dict, w_lookup: dict,
    global_mean: float = 0.0, global_std: float = 1.0,
) -> EngineeredRecipe:
    """Layer 95 PART B: frozen recipe for one per-group distribution-distance
    feature. Stores the per-group distance scalar lookups + the pooled-global
    stats; replay maps a row's group key through the lookup for
    ``distance_type``. Unseen groups fall back to 0. Replay reads only X (no y),
    so transform() is leakage-free."""
    from .engineered_recipes import EngineeredRecipe

    if distance_type not in _VALID_DISTANCE_TYPES:
        raise ValueError(f"group_distance distance_type must be one of " f"{_VALID_DISTANCE_TYPES}; got {distance_type!r}")
    return EngineeredRecipe(
        name=name,
        kind="group_distance",
        src_names=(str(group_col), str(num_col)),
        extra={
            "group_col": str(group_col),
            "num_col": str(num_col),
            "distance_type": str(distance_type),
            "z_lookup": {str(k): float(v) for k, v in z_lookup.items()},
            "kl_lookup": {str(k): float(v) for k, v in kl_lookup.items()},
            "w_lookup": {str(k): float(v) for k, v in w_lookup.items()},
            "global_mean": float(global_mean),
            "global_std": float(global_std),
        },
    )

# ---------------------------------------------------------------------------
# Auto-detection helpers (shared shape with Layer 88)
# ---------------------------------------------------------------------------

def hybrid_group_distance_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    group_cols: Optional[Sequence[str]] = None,
    num_cols: Optional[Sequence[str]] = None,
    top_k: int = 6,
    n_bins_mi: int = 10,
    min_mi: float = 1e-4,
    min_uplift: float = 0.0,
    alpha: Optional[float] = 0.05,
) -> tuple[pd.DataFrame, list[str], list[EngineeredRecipe], pd.DataFrame]:
    """End-to-end per-group distribution-distance FE pipeline.

    1. Auto-detect ``group_cols`` / ``num_cols`` when not supplied.
    2. Materialise per-group z / KL / Wasserstein-1 distance from the global
       distribution, broadcast to rows.
    3. Score by ``MI(col; y)`` and gate by uplift over the source num_col
       marginal MI (Layer 88's ``score_grouped_quantile_by_mi_uplift``); keep
       the top ``top_k`` survivors.
    4. Append survivors to X; return ``(X_aug, appended, recipes, scores)``.

    ``y`` is consumed only by the MI gate; the persisted recipes carry no ``y``
    reference, so transform() replay is leakage-free.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"hybrid_group_distance_fe: X must be a pandas DataFrame; got " f"{type(X).__name__}")
    if group_cols is None or len(group_cols) == 0:
        group_cols = auto_detect_group_cols(X, caller="group_distance")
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

    enc_df, raw_recipes = generate_group_distance_features(
        X, group_cols, num_cols,
    )
    if enc_df.empty:
        return X, [], [], pd.DataFrame()

    from ._grouped_quantile_fe import score_grouped_quantile_by_mi_uplift

    eng_to_source = {name: raw_recipes[name]["num_col"] for name in enc_df.columns}
    scores = score_grouped_quantile_by_mi_uplift(
        X, enc_df, y, n_bins=n_bins_mi, eng_to_source=eng_to_source,
    )
    keep = scores[(scores["mi"] >= float(min_mi)) & (scores["uplift"] >= float(min_uplift)) & passes_added_information(scores, alpha)]
    winners = list(keep["engineered_col"].head(int(top_k)))
    if not winners:
        return X, [], [], scores

    X_aug = pd.concat([X, enc_df[winners]], axis=1)
    recipes = []
    for name in winners:
        payload = raw_recipes[name]
        recipes.append(build_group_distance_recipe(name=name, **payload))
    return X_aug, winners, recipes, scores
