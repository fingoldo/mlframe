"""Plug-in MI estimator helpers (numba + CUDA variants + dispatchers) carved out of ``mlframe.feature_selection.filters.hermite_fe``.

Re-imported at the parent's module bottom so historical ``from mlframe.feature_selection.filters.hermite_fe import plugin_mi_classif_dispatch`` resolves
transparently.

The CPU edge-binning twin of the resident CUDA plug-in MI of this module is ``_fe_edge_mi`` (it bins by percentile edge exactly as the device kernel does, so the CPU and GPU batchers score tied columns
identically; the contract is pinned in ``_fe_mi_contract``).
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import threading
import weakref
from types import ModuleType
from typing import Any

import numpy as np

from mlframe.feature_selection.filters._fast_host_ops import take_columns
from mlframe.feature_selection.filters._fe_gpu_batch._devices import crit_float_dtype
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.utils.log_throttle import log_throttle

from ._fe_gpu_vram import current_memory_pool

try:
    from numba import njit, prange

    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False
    from mlframe._numba_fallback import njit

    def prange(n):
        """No-numba fallback: plain ``range``."""
        return range(n)


# The plug-in MI kernels moved to _numba_utils (cross-module @njit invariant); re-imported here for the in-file dispatchers.
from collections.abc import Iterator

from mlframe._numba_parallel_guard import parallel_kernel_entry
from mlframe.feature_selection.filters._device_sort_safe import device_percentile  # thrust aborts the process on a short pool

from ._numba_utils import _plugin_mi_classif_njit, _plugin_mi_regression_njit  # noqa: F401 -- used by plugin_mi_classif_dispatch and re-exported

logger = logging.getLogger("mlframe.feature_selection.filters.hermite_fe")


@njit(cache=True, fastmath=True, nogil=True)
def _plugin_mi_from_binned_njit(x_binned: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    """Plug-in MI given pre-binned x. Skips the ``np.argsort`` step inside
    :func:`_plugin_mi_classif_njit`; the caller does the argsort + bin
    assignment in pure numpy (which is ~1.6x faster than numba-wrapped ``np.argsort`` at n=1500, measured 2026-05-20 — numba's argsort dispatch eats ~70us out of
    92us total).

    This is the kernel that numba is genuinely good at: tight nested histogram loops, log/log_n math, plug-in MI summation. Bench at n=1500, n_classes=3: ~10us per
    call, vs ~128us for the full ``_plugin_mi_classif_njit``.
    """
    # Lazy import of parent-resident helpers: ``.hermite_fe`` re-imports this sibling at its bottom, so a top-level ``from .hermite_fe import ...`` would create a
    # hard cycle the meta-test flags.
    n = x_binned.shape[0]
    if n == 0:
        return 0.0  # empty column: the y[0] below would OOB-crash (numba native access violation)
    # Class axis spans [y_min, y_max]; labels may be negative / non-dense. See _plugin_mi_classif_njit for the AV this guards against.
    y_min = y[0]
    y_max = y[0]
    for i in range(1, n):
        if y[i] < y_min:
            y_min = y[i]
        if y[i] > y_max:
            y_max = y[i]
    n_classes = (y_max - y_min) + 1

    hist_xy = np.zeros((n_bins, n_classes), dtype=np.int64)
    hist_x = np.zeros(n_bins, dtype=np.int64)
    hist_y = np.zeros(n_classes, dtype=np.int64)
    for i in range(n):
        b = x_binned[i]
        c = y[i] - y_min
        hist_xy[b, c] += 1
        hist_x[b] += 1
        hist_y[c] += 1

    log_n = math.log(n)
    mi = 0.0
    for b in range(n_bins):
        if hist_x[b] == 0:
            continue
        log_hx = math.log(hist_x[b])
        for c in range(n_classes):
            n_xy = hist_xy[b, c]
            if n_xy == 0 or hist_y[c] == 0:
                continue
            mi += (n_xy / n) * (math.log(n_xy) + log_n - log_hx - math.log(hist_y[c]))
    if mi < 0.0:
        mi = 0.0
    return mi


def plugin_mi_classif_fast(x: np.ndarray, y: np.ndarray, n_bins: int = 20) -> float:
    """Faster single-column plug-in MI: numpy argsort + njit histogram math.

    Measured 2026-05-20 at n=1500 (CMA-ES inner-loop scale):
    - ``_plugin_mi_classif_njit`` (all-in-numba):                    128us
    - ``plugin_mi_classif_fast`` (numpy argsort + njit histogram):  ~67us
    -> **~1.9x speedup** on the hottest path. Numerical result is bit-for-bit identical (same quantile-bin recipe, same plug-in MI formula).

    Usage scope: SINGLE-COLUMN (k=1) hot paths only. For batch (k>=5), the parallel ``_plugin_mi_classif_batch_njit`` (prange over columns) wins over the
    per-column-numpy-argsort loop here. Exposed publicly for ad-hoc callers that compute single-column MI in a tight loop (e.g. residualised baseline pairs);
    ``plugin_mi_classif_dispatch`` does NOT auto-route here because it already passes batches through the prange path which beats this implementation at k>=5.
    """
    # Lazy import of parent-resident helpers: ``.hermite_fe`` re-imports this sibling at its bottom, so a top-level ``from .hermite_fe import ...`` would create a
    # hard cycle the meta-test flags.
    from mlframe.feature_selection.filters.hermite_fe.shared import quantile_bin_numpy as _quantile_bin_numpy

    x_binned = _quantile_bin_numpy(x, n_bins)
    return float(
        _plugin_mi_from_binned_njit(
            x_binned,
            np.asarray(y, dtype=np.int64),
            n_bins,
        )
    )


# --- Fused per-cell MI-contribution kernel (GPU-saturation Task #2) ----------------------- The plug-in MI reduction below built the per-cell nat contribution as
# a chain of ~8 SEPARATE cupy elementwise launches over the (k, n_bins, n_classes) joint histogram (mask, 3x where, 3x log, the fused-by-hand mul/add/sub, then
# where(mask,...,0)). nsys on the F2-100k GPU fit attributed a large slice of the thousands of TINY cupy launches (cupy_power/multiply/add/sub/copy +
# cupy_sum/mean) to this block, fired once per raw column AND per engineered candidate in the orth-univariate FE path. ``cp.fuse`` collapses that whole per-cell
# chain into ONE elementwise kernel launch -> N launches become 1. The marginal logs (log_x over (k,n_bins), log_y over (k,n_classes)) stay as 2 small launches
# outside the fuse (they are reductions' inputs broadcast into the big array), so the big (k,nbins,nclasses) array is touched by a SINGLE kernel instead of ~6.
# SELECTION-EQUIVALENT (not bit-identical): the cell value is the SAME expression hist/n*(log(safe)+log_n - logx - logy) zeroed where hist==0, but the fused
# broadcast ``- logx - logy`` may re-associate vs the unfused ``- log(safe_x)[:,:,None] - log(safe_y)[:,None,:]`` -> ~1e-18 FP round-off (test_gpu_fused_mi_term
# pins max abs diff 3.5e-18, ~10 orders below any MI-ranking / FE-selection threshold). Default ON; ``MLFRAME_FE_GPU_FUSE_MI=0`` restores the exact unfused chain.
_FUSED_MI_TERM = None  # module-level cp.fuse singleton (lazy-built; never on an instance -> pickle-safe)


def _get_fused_mi_term():
    """Lazy-build the cp.fuse'd per-cell MI-contribution kernel. Inputs are broadcastable f64 arrays:
    ``hxyc`` (k,nb,nc) joint counts, ``logx`` (k,nb,1) = log(safe hist_x), ``logy`` (k,1,nc) = log(safe hist_y), plus scalars ``inv_n`` (=1/n) and ``log_n``.
    Returns the per-cell nat contribution, 0 where the joint count is 0 - the EXACT expression the unfused chain computed."""
    global _FUSED_MI_TERM
    if _FUSED_MI_TERM is None:
        import cupy as cp

        @cp.fuse()
        def _term(hxyc, logx, logy, inv_n, log_n):
            """Per-cell MI nat contribution from joint/marginal log-counts, 0 where the joint count is 0."""
            # cp.where(hxyc>0, hxyc, 1.0) feeds the log so log(0) never fires (matches the safe_xyc guard);
            # the outer where zeroes empty cells, mirroring the njit ``if n_xy==0: continue`` short-circuit.
            safe = cp.where(hxyc > 0, hxyc, 1.0)
            contrib = (hxyc * inv_n) * (cp.log(safe) + log_n - logx - logy)
            return cp.where(hxyc > 0, contrib, 0.0)

        _FUSED_MI_TERM = _term
    return _FUSED_MI_TERM


try:
    from numba import njit as _njit
    from numba import prange as _prange

    @_njit(parallel=True, cache=True)
    def _offset_dwarfs_spread_njit(x, ratio, tiny):  # pragma: no cover - numba
        """Whether any column of ``x`` has ``|mean| > ratio * max(std, tiny)``; double precision accumulators, two passes per column, no double precision copy of ``x``."""
        n, k = x.shape
        nb = 64
        step = (n + nb - 1) // nb
        sums = np.zeros((nb, k))
        for b in _prange(nb):
            for i in range(b * step, min(n, (b + 1) * step)):
                for j in range(k):
                    sums[b, j] += x[i, j]
        mean = sums.sum(axis=0) / n
        ssq = np.zeros((nb, k))
        for b in _prange(nb):
            for i in range(b * step, min(n, (b + 1) * step)):
                for j in range(k):
                    d = x[i, j] - mean[j]
                    ssq[b, j] += d * d
        std = np.sqrt(ssq.sum(axis=0) / n)
        flags = np.zeros(k, dtype=np.uint8)
        for j in range(k):
            if abs(mean[j]) > ratio * max(std[j], tiny):
                flags[j] = 1
        return flags.any()

except ImportError:  # pragma: no cover
    _offset_dwarfs_spread_njit = None


def _binning_dtype(X_cols: np.ndarray):
    """The dtype the rank binning runs in: the criterion float, unless a column's offset dwarfs its spread.

    Float32 has a step of about offset * 6e-8, so a column near 1e8 with a spread of 1e-4 has its distinct values merged into one bin. Such
    columns are binned in double; ordinary columns keep the float32 criterion dtype, so the common case stays fast.
    """
    if isinstance(X_cols, np.ndarray) and X_cols.size:
        # Intentional float64: the dtype an offset-dominated column needs to keep its spread
        if _offset_dwarfs_spread_njit is not None and X_cols.ndim == 2 and X_cols.dtype in (np.float32, np.float64):
            # Intentional float64: the dtype an offset-dominated column needs to keep its spread
            if _offset_dwarfs_spread_njit(X_cols, 1000.0, float(np.finfo(np.float64).tiny)):
                # Intentional float64: the dtype an offset-dominated column needs to keep its spread
                return np.float64
            return crit_float_dtype()
        x = np.asarray(X_cols, dtype=np.float64)  # Intentional float64: columns with a large offset are binned in double so the edges are not lost to float32 rounding
        spread = x.std(axis=0)
        offset = np.abs(x.mean(axis=0))
        if np.any(offset > 1000.0 * np.maximum(spread, np.finfo(np.float64).tiny)):  # Intentional float64: offset-to-spread test in float64 as on the host
            return np.float64
    return crit_float_dtype()


_SSQ_KERNEL: dict = {}


def _centred_ssq_kernel(cp: Any) -> Any:
    """Per-column sum of squared deviations from a given double mean, accumulated in double (one reduction launch over the resident block)."""
    with _CUDA_KERNELS_LOCK:
        kern = _SSQ_KERNEL.get("k")
        if kern is None:
            # Intentional float64: MI runs in double when an offset dwarfs the spread (precision rescue); double moment accumulators
            kern = _SSQ_KERNEL["k"] = cp.ReductionKernel(
                # Intentional float64: MI runs in double when an offset dwarfs the spread (precision rescue); double moment accumulators
                "T x, float64 m", "float64 y", "((double)x - m) * ((double)x - m)", "a + b", "y = a", "0", "fe_centred_ssq"
            )
        return kern


def _offset_dwarfs_spread_device(cp: Any, x_gpu: Any) -> bool:
    """:func:`_binning_dtype`'s offset-to-spread test on the resident (n, K) block: a column whose mean is more than 1000 spreads from zero asks for double precision. The two passes accumulate in double."""
    n = int(x_gpu.shape[0])
    # Intentional float64: MI runs in double when an offset dwarfs the spread (precision rescue); double moment accumulators
    mean = x_gpu.sum(axis=0, dtype=cp.float64) / n
    std = cp.sqrt(_centred_ssq_kernel(cp)(x_gpu, mean, axis=0) / n)
    # Intentional float64: MI runs in double when an offset dwarfs the spread (precision rescue); double moment accumulators
    return bool((cp.abs(mean) > 1000.0 * cp.maximum(std, float(np.finfo(np.float64).tiny))).any())


def _plugin_mi_classif_batch_cuda(X_cols: np.ndarray, y: np.ndarray, n_bins: int = 20) -> np.ndarray:
    """Cupy batch plug-in MI. Quantile-bins each column on GPU via ``cp.argsort`` -> rank-to-bin lookup, then computes joint histograms via a single ``cp.bincount``
    across (col, bin, class) flat indices. Equivalent to :func:`_plugin_mi_classif_batch_njit` up to fp64 round-off on continuous data. The bins are cut at
    percentile edges, not at rank positions, so at tied values the two can assign a row to adjacent bins; that is the accepted trade of the relaxed binning, not a
    round-off difference.
    """
    # Lazy import of parent-resident helpers: ``.hermite_fe`` re-imports this sibling at its bottom, so a top-level ``from .hermite_fe import ...`` would create a
    # hard cycle the meta-test flags.
    import cupy as cp

    # Admission before the whole (n, K) matrix crosses to the card: a refusal returns the njit result, the reference this path is checked against.
    from ._fe_gpu_vram import fe_gpu_has_vram_cushion

    if not fe_gpu_has_vram_cushion(2 * int(X_cols.nbytes)):
        from .hermite_fe.shared import plugin_mi_classif_batch_njit as _plugin_mi_classif_batch_njit  # lazy: hermite_fe re-imports this module

        return np.asarray(_plugin_mi_classif_batch_njit(X_cols, y, n_bins))
    if isinstance(X_cols, np.ndarray) and X_cols.ndim == 2 and X_cols.size and X_cols.dtype == np.float32:
        X_gpu = cp.asarray(
            X_cols
        )  # the narrow bytes cross the bus; the offset test and a widening to double (exact) run on the card instead of a host pass over the block
        # Intentional float64: MI runs in double when an offset dwarfs the spread (precision rescue); double moment accumulators
        X_gpu = X_gpu.astype(cp.float64) if _offset_dwarfs_spread_device(cp, X_gpu) else X_gpu.astype(crit_float_dtype(), copy=False)
    else:
        X_gpu = cp.asarray(X_cols, dtype=_binning_dtype(X_cols))
    # y is the fit-constant target: resident-cache it (same role string as the already-fixed ``_orth_mi_backends.py`` / ``_binned_numeric_agg_fe.py`` sites) so it
    # uploads ONCE per fit instead of once per call, AND so the SAME device object comes back across calls - which lets the downstream ``(id(y_gpu), y_min)`` shift
    # memo in ``_plugin_mi_classif_batch_cuda_resident`` actually hit (it can never hit while y_gpu is rebuilt fresh every call, since id(y_gpu) changes every time).
    from ._fe_resident_operands import resident_operand

    y_gpu = resident_operand(y, "y_mi_classif", dtype=np.int64)
    return np.asarray(_plugin_mi_classif_batch_cuda_resident(X_gpu, y_gpu, n_bins))


# (id(y_gpu), y_min) -> (weakref to y_gpu, shifted (y - y_min) device vector); a hit must be the SAME live y_gpu, an id alone can be reused. y is a fit-constant, so the shift recurs identically
# across the per-chunk MI calls; memoize to launch it ONCE per fit (module-level -> never on a pickled instance).
_SHIFTED_Y_CACHE: dict = {}
# Held across the check-clear-insert below: threaded FE workers share this dict.
_SHIFTED_Y_CACHE_LOCK = threading.Lock()


def _shifted_y_cached(y_gpu, y_min: int):
    """``y_gpu - y_min``, memoized per (live y_gpu, y_min): a hit must be the SAME array object, since an ``id`` is reused once its array is freed."""
    key = (id(y_gpu), y_min)
    with _SHIFTED_Y_CACHE_LOCK:
        entry = _SHIFTED_Y_CACHE.get(key)
        if entry is not None and entry[0]() is y_gpu and entry[1].shape == y_gpu.shape:
            return entry[1]
        shifted = y_gpu - y_min
        if len(_SHIFTED_Y_CACHE) > 8:
            _SHIFTED_Y_CACHE.clear()
        _SHIFTED_Y_CACHE[key] = (weakref.ref(y_gpu), shifted)
        return shifted


def relaxed_candidate_dtype(cp: ModuleType) -> Any:
    """The dtype a selection-gate producer should emit its candidate block in: float32 when the relaxed criterion dtype is on (the plug-in MI would otherwise cast the finished
    double precision block to float32 itself, a full extra pass and a double-width buffer), else double precision. Casting each element at the store gives the same float32 values as casting the finished block.
    """
    try:
        from ._fe_gpu_batch._devices import crit_float_dtype

        # Intentional float64: the policy-off branch of the crit-dtype helper; the strict default is f64.
        return cp.float32 if crit_float_dtype() == cp.float32 else cp.float64
    except Exception as e:  # nosec B110 - optional dependency import guard
        logger.debug("crit_float_dtype() lookup failed, producers keep double precision: %s", e)
        # Intentional float64: fallback when the crit-dtype lookup fails; producers keep the strict f64.
        return cp.float64


def _radix_edges_in_column_blocks(cp, X_gpu, n_bins: int):
    """``_radix_select_interior_edges`` of the ``(n, k)`` matrix computed over column blocks sized from the memory the pool can still hand out (halved on a
    further out-of-memory), concatenated: the same edges, since each column's edges depend only on that column. ``None`` when even one column does not fit."""
    from ._gpu_resident_select import _radix_select_interior_edges

    n, k = int(X_gpu.shape[0]), int(X_gpu.shape[1])
    pool = current_memory_pool(cp)
    try:
        pool.free_all_blocks()
        free = int(cp.cuda.Device().mem_info[0])
        limit = int(pool.get_limit() or 0)
        if limit:
            free = min(free, max(0, limit - int(pool.used_bytes())))
    except Exception as _silent_exc:
        logger.warning("_hermite_fe_mi.py: device free memory unknown (%r); the block width falls back to one column", _silent_exc)
        free = 0
    width = max(1, min(k, (free // 3) // max(1, n * X_gpu.dtype.itemsize)))  # the block, its transpose and the kernel scratch
    parts = []
    start = 0
    while start < k:
        stop = min(k, start + width)
        try:
            part = _radix_select_interior_edges(cp.ascontiguousarray(X_gpu[:, start:stop]), n_bins)
        except Exception as exc:  # best-effort: the percentile path computes the same edges
            if "Out of memory" in str(exc) and width > 1:
                width = max(1, width // 2)
                continue
            logger.debug("column-block radix edges failed (%s); percentile path", exc)
            return None
        if part is None:
            return None
        parts.append(part)
        start = stop
    log_throttle(
        logger,
        "radix_edges_column_blocks",
        logging.INFO,
        "radix edges for a %d x %d matrix computed in column blocks of %d (the whole transpose did not fit the pool)",
        n,
        k,
        width,
    )
    return parts[0] if len(parts) == 1 else cp.concatenate(parts, axis=1)


def _resident_mi_candidates(X_gpu, n_bins: int, *, keep_dtype: bool, relax_binning: bool, x_is_cm: bool):
    """The target-free part of the resident plug-in MI: the candidate matrix cast to its working dtype and its per-column interior quantile edges.

    Returns ``(X_gpu, x_is_cm, x_cm, interior)``: the matrix as the scoring kernel will read it, its layout flag, the ``(k, n)`` column-major copy when one was made, and the
    ``(n_bins - 1, k)`` edges. None of it depends on the label vector, so a caller that scores the same candidates against many label vectors (a permutation null) prepares it once
    and hands it back through ``candidate_cache``.
    """
    import cupy as cp

    k = int(X_gpu.shape[0] if x_is_cm else X_gpu.shape[1])
    # Intentional float64: dtype identity check against the f64 producer output, not a compute dtype.
    if not (keep_dtype and X_gpu.dtype == cp.float32) and X_gpu.dtype != cp.float64:
        X_gpu = X_gpu.astype(crit_float_dtype(), copy=False)  # a matrix already in the crit dtype is read as it is (nothing here writes into it)
    # relax_binning (nvprof-driven): the radix-select quantile discretiser is the #1 GPU kernel on
    # the F2 STRICT profile (radix_select_interp_f64_v2, ~21%); a clean CUDA-event A/B shows the f32 radix reads
    # half the bytes and runs 1.3-1.8x on the real F2 candidate shapes (max|val| ~7.5e5, no f32 overflow) with
    # 0.29% boundary-row code drift - SELECTION-EQUIVALENT, the same contract keep_dtype's f32 FE-batch path relies on. OPT-IN only: the SELECTION callers
    # (op-candidate / binagg / dispersion gates) pass True; the generic entry stays f64 so the CUDA==njit bit-close contract (test_batch_cuda_matches_njit) is
    # unchanged. Gated on MLFRAME_CRIT_DTYPE_RELAXED (default ON) so =0 restores strict f64 everywhere.
    # Intentional float64: dtype identity check against the f64 producer output.
    if relax_binning and X_gpu.dtype == cp.float64:
        try:

            if crit_float_dtype() == cp.float32:
                X_gpu = X_gpu.astype(cp.float32)
        except Exception as e:  # nosec B110 - optional dependency import guard
            logger.debug("crit_float_dtype() lookup failed, keeping the default dtype: %s", e)
    # Per-column quantile binning via cp.percentile EDGES + searchsorted. Replaced the argsort -> rank -> uncoalesced-scatter path (the dominant ~69%-of-MI cost).
    # Measured 7.84x faster (n=200k K=384: 7781ms -> 993ms) with the SAME feature ranking (Spearman 1.0, argmax match). Per-column edges depend ONLY on that column,
    # so the binning is chunk-INVARIANT (verified on CPU:
    # test_percentile_binning_chunk_invariant). TRADE-OFF: edge-based equi-frequency vs the njit MI's rank-based -> not bit-identical to njit at ties, an approved
    # trade (features unchanged; MRMR selection-equivalence tests still pass). (bench-rejected f32 sort keys: 0.97x, no win.) Sort-free EXACT interior quantile edges
    # via radix-select (GPU-time reduction): cp.percentile bins via a comparison MERGE-sort over the whole (n, k) matrix - the single largest DeviceMergeSort source
    # in the F2 STRICT profile. _radix_select_interior_edges extracts the same order-statistic edges WITHOUT a sort and is BIT-IDENTICAL in the resulting codes
    # (maxdiff 0, verified) - so this preserves the existing exact contract, no test re-frame. Falls back to cp.percentile when the radix path is inapplicable (R over
    # cap / shared-mem over limit / k==1 cupy-axis bug) or disabled (MLFRAME_FE_GPU_RADIX_EDGES=0).
    interior = None
    x_cm = None  # the (k, n) column-major copy, made once if the radix path runs and shared with the MI kernel
    # k >= 1: radix-select is correct for single-column too (verified maxdiff 0 vs np.percentile) - unlike cp.percentile(axis=0) which has the k==1 axis bug, so the
    # k==1 fallback below only fires if radix returns None. Routing k==1 here uses the sort-free path on single-column chunks too.
    if k >= 1:
        try:
            from ._gpu_resident_select import _radix_select_interior_edges, _transpose_to_cm, fe_gpu_radix_edges_enabled

            if fe_gpu_radix_edges_enabled():
                # ONE transpose for both consumers: the radix select and the MI kernel each need the (k, n) column-major copy of this matrix
                if x_is_cm:
                    x_cm = X_gpu
                    interior = _radix_select_interior_edges(X_gpu, n_bins, data_is_cm=True)
                else:
                    # Intentional float64: dtype identity check, both producer dtypes.
                    x_cm = _transpose_to_cm(X_gpu) if X_gpu.flags.c_contiguous and X_gpu.dtype in (cp.float32, cp.float64) else None
                    interior = _radix_select_interior_edges(X_gpu, n_bins, cm_hint=x_cm)  # (n_bins-1, k), sort-free, == edges[1:-1]
        except Exception as e:
            interior, x_cm = None, None
            if not x_is_cm and "Out of memory" in str(e):
                # the (k, n) transpose of the whole matrix does not fit the pool (1M rows): the edges are per column, so column blocks that fit give the same edges
                interior = _radix_edges_in_column_blocks(cp, X_gpu, n_bins)
            if interior is None:
                logger.warning("_radix_select_interior_edges failed, falling back to the exact percentile path: %s", e)
    if interior is None and x_is_cm:
        X_gpu = cp.ascontiguousarray(X_gpu.T)  # the percentile fallback and the code-path MI work on the (n, k) matrix
        x_is_cm = False
        x_cm = None
    if interior is None and k >= 1 and int(X_gpu.shape[0]) > 0:
        # many bins: the single radix launch has more order statistics than its shared histograms hold, so the interior quantiles are selected in groups
        # (each order statistic is independent of the others) instead of cp.percentile's full sort; the fractions are formed as cp.percentile forms them
        from ._gpu_resident_select import radix_quantiles_grouped

        interior = radix_quantiles_grouped(X_gpu, np.linspace(0.0, 100.0, n_bins + 1)[1:-1] / 100.0)
    if interior is None:
        qs = cp.linspace(0.0, 100.0, n_bins + 1)
        if k == 1:
            # CUPY BUG GUARD: cp.percentile(X, axis=0) returns WRONG edges for a single-column (n, 1) array; ravel to 1D where cp.percentile is correct, then restore shape.
            edges = device_percentile(X_gpu.ravel(), qs).reshape(-1, 1)  # (n_bins+1, 1)
        else:
            edges = device_percentile(X_gpu, qs, axis=0)  # (n_bins+1, k) per-column quantile edges
        interior = edges[1:-1]
    return X_gpu, x_is_cm, x_cm, interior


def _plugin_mi_classif_batch_cuda_resident(
    X_gpu,
    y_gpu,
    n_bins: int = 20,
    *,
    y_min=None,
    n_classes=None,
    keep_dtype: bool = False,
    relax_binning: bool = False,
    x_is_cm: bool = False,
    candidate_cache: "dict | None" = None,
    return_device: bool = False,
):
    """MATRIX-NATIVE plug-in MI on ALREADY-RESIDENT cupy arrays - the H2D-FREE core of
    :func:`_plugin_mi_classif_batch_cuda`. ``X_gpu`` is an (n, k) cupy double precision candidate
    matrix, ``y_gpu`` an (n,) cupy integer label vector, BOTH already on the device. This is the entry point a matrix-native caller uses when it built/holds its
    candidate columns on the GPU - it skips the per-call ``cp.asarray`` H2D that the dispatcher's ground-truth note records as the 2x-slowdown cause (measured:
    forcing the H2D path on is 52s -> 105s), so MI runs on the device with NO transfer. Math is identical to the host-input variant (same percentile-edge
    equi-frequency binning + plug-in MI). Returns a host (k,) double precision array of MI values (a device array with ``return_device=True``).

    ``keep_dtype`` (default False -> the legacy f64 contract): when True AND ``X_gpu`` is float32, the f32 is kept through the radix-edge SELECT (the dominant ~67%
    kernel reads half the bytes -> coalesced f32 select) instead of being upcast to f64. The interp edges and the plug-in MI math stay f64 (counts are integers), so
    the only effect is f32-precision order statistics -> SELECTION-EQUIVALENT (not bit-identical) to the f64 path: the edges differ from f64 only at ties, where f32
    rounding can move a boundary row. Use ONLY where the caller validates selection-equivalence (the f32 FE-batch path).

    ``x_is_cm``: ``X_gpu`` is the ``(k, n)`` C-order column-major block (column ``j`` of the candidate matrix is row ``j``), which is what the edge select and the MI kernel read,
    so a producer that builds it that way saves the transpose; the result is the same values in the same column order."""
    import cupy as cp

    if x_is_cm:
        k, n = X_gpu.shape
    else:
        n, k = X_gpu.shape
    if n == 0 or k == 0:
        zeros = np.zeros(k, dtype=_crit_np_dtype())
        return cp.asarray(zeros) if return_device else zeros
    candidate_state = candidate_cache.get("state") if candidate_cache is not None else None
    if y_gpu.dtype != cp.int64:
        y_gpu = y_gpu.astype(cp.int64)
    # Class axis spans [y_min, y_max]; labels may be negative / non-dense. Offset by y_min so the bincount index never underflows. y's min/max are a fit-CONSTANT (the
    # same label vector across every pair x chunk), so when the caller passes them (computed ONCE for the whole pair sweep) skip the per-call cp.min/cp.max + scalar
    # D2H - nsys showed this exact line is the #1 source of the 71k cp.max reductions and a huge slice of the 100k tiny D2H in the per-pair x per-chunk MRMR loop.
    # Bit-identical: y is invariant, so the offset + bincount layout are unchanged.
    if y_min is None or n_classes is None:
        _ymm = cp.asnumpy(cp.stack((cp.min(y_gpu), cp.max(y_gpu))))
        y_min = int(_ymm[0])
        n_classes = int(_ymm[1]) - y_min + 1  # == max(orig)-y_min+1, i.e. max of the shifted y plus 1
    # y is a fit-CONSTANT and y_min a fit-CONSTANT, so ``y_gpu - y_min`` yields the IDENTICAL shifted vector on every per-chunk / per-candidate call. Skip it entirely
    # when y_min == 0 (already 0-based dense labels, the common case -> the subtraction is a pure no-op that still launched), and memoize the shifted vector keyed on
    # (id(y_gpu), y_min) otherwise so the launch happens ONCE per fit, not once per MI batch. Bit-identical.
    if y_min:
        y_gpu = _shifted_y_cached(y_gpu, int(y_min))

    if candidate_state is None:
        candidate_state = _resident_mi_candidates(X_gpu, n_bins, keep_dtype=keep_dtype, relax_binning=relax_binning, x_is_cm=x_is_cm)
        if candidate_cache is not None:
            candidate_cache["state"] = candidate_state
    X_gpu, x_is_cm, x_cm, interior = candidate_state
    # MEGA-FUSION: bin (binary-search on interior edges) + joint histogram + plug-in MI in ONE RawKernel, collapsing the separate _searchsorted_codes kernel + the
    # (n,K) int code array + binned_mi_from_codes_gpu into a single launch. Bin codes equal _searchsorted_codes bit-for-bit (same f64 edges, side='right') ->
    # selection-equivalent (resident-FE recovery is rank/Spearman-checked). Falls back to the codes path when the (n_bins*n_classes) shared tile won't fit.
    from ._fe_batched_mi import binned_mi_from_codes_gpu, binned_mi_from_values_gpu

    # codes_trusted: y_gpu was shifted to dense 0-based above (y_min subtracted) -> the y-range guard cannot
    # fire; skip its blocking min/max sync on the resident MI hot path (FIX1).
    _mi_v = binned_mi_from_values_gpu(None if x_is_cm else X_gpu, interior, y_gpu, int(n_bins), int(n_classes), codes_trusted=True, x_cm=x_cm, return_device=return_device)
    if _mi_v is not None:
        return _mi_v
    if x_is_cm:
        X_gpu = cp.ascontiguousarray(X_gpu.T)  # (n, k) for the code-path fallback below
    from ._gpu_resident_fe import _searchsorted_codes

    X_binned = _searchsorted_codes(X_gpu, interior).astype(cp.int64, copy=False)
    # codes_trusted: X_binned is searchsorted-produced (dense 0..n_bins-1) and y_gpu was shifted to dense 0-based above, so the in-range guard cannot fire - skip its
    # blocking min/max sync (FIX1), matching the binned_mi_from_values_gpu call above that already trusts these same codes.
    codes_mi = binned_mi_from_codes_gpu(X_binned, y_gpu, kx_per_col=[int(n_bins)] * k, ky=int(n_classes), codes_trusted=True)
    return cp.asarray(codes_mi) if return_device else codes_mi


def plugin_mi_classif_dispatch(x: np.ndarray, y: np.ndarray, n_bins: int = 20) -> float:
    """Single-column plug-in MI for continuous x and discrete y.

    This docstring used to claim the dispatch routes "via the kernel tuning cache (per-host measurement-backed)" - it does not; every code path below falls through
    to a GROUND-TRUTH OVERRIDE that always returns the njit backend (justified inline by real end-to-end measurements showing even a concurrency-aware tuner
    under-counts this path). A KTC-driven auto-tune does happen for a DIFFERENT kernel (``polyeval``'s CPU/CUDA crossover, in ``_hermite_oracle.py``) -
    not here. Override via ``MLFRAME_MI_BACKEND`` env var (``njit`` | ``cuda``) to force a specific backend.
    """
    # Lazy import of parent-resident helpers: ``.hermite_fe`` re-imports this sibling at its bottom, so a top-level ``from .hermite_fe import ...`` would create a
    # hard cycle the meta-test flags.
    from mlframe.feature_selection.filters.hermite_fe.shared import CUDA_AVAILABLE as _CUDA_AVAILABLE
    from mlframe.feature_selection.filters.hermite_fe.shared import plugin_mi_classif_cuda as _plugin_mi_classif_cuda

    from ._gpu_policy import gpu_globally_disabled

    forced = os.environ.get("MLFRAME_MI_BACKEND", "")
    if forced == "njit":
        return float(_plugin_mi_classif_njit(x, y, n_bins))
    if forced == "cuda":
        if _CUDA_AVAILABLE:
            return _plugin_mi_classif_cuda(x, y, n_bins)
        return float(_plugin_mi_classif_njit(x, y, n_bins))
    # Consult the kernel tuning cache. Fallback to njit when cuda unavailable OR the global GPU
    # off-switch is set (cupy ignores MLFRAME_DISABLE_GPU / CUDA_VISIBLE_DEVICES="" on its own).
    if not _CUDA_AVAILABLE or gpu_globally_disabled():
        return float(_plugin_mi_classif_njit(x, y, n_bins))
    # GROUND-TRUTH OVERRIDE: default njit (see the batch dispatch below for the full rationale - even the concurrency-aware tuner still under-counts this path by ~5x
    # vs the end-to-end fit). MLFRAME_MI_BACKEND =cuda forces GPU.
    return float(_plugin_mi_classif_njit(x, y, n_bins))


_COLUMN_MI_MEMO: "dict[tuple, float]" = {}  # (column content, target content, bins, dtype, rows, rank binning) -> plug-in MI; filled by plugin_mi_classif_batch_dispatch
_COLUMN_MI_MEMO_MAX = 400_000  # entries kept (a float and a key each); the memo is dropped when it fills up
_COLUMN_MI_MEMO_LOCK = threading.Lock()
_MEMO_OFF = threading.local()


@contextlib.contextmanager
def column_mi_memo_disabled() -> "Iterator[None]":
    """Scope in which this thread's batch MI calls skip the column memo: resampled blocks never repeat, so fingerprinting them only costs time."""
    prev = getattr(_MEMO_OFF, "on", False)
    _MEMO_OFF.on = True
    try:
        yield
    finally:
        _MEMO_OFF.on = prev


def plugin_mi_classif_batch_dispatch(X_cols: np.ndarray, y: np.ndarray, n_bins: int = 20, *, rank_binning: bool = False) -> np.ndarray:
    """Batch plug-in MI per column of ``X_cols`` against discrete ``y``, scoring each distinct (column, target) once.

    The families of one fit score the same columns against the same target again and again (a raw column and each family's re-derivation of it: about a fifth of the column scorings of a fit with every family
    on are exact repeats), and the MI of a column does not depend on the other columns of its batch, so a column seen before takes its stored value and only the new ones are scored. A host matrix only;
    ``MLFRAME_COLUMN_MI_MEMO=0`` switches it off. ``rank_binning``: the caller needs rank binning, so the edge-binned device kernel is not used (the memo keeps the two apart)."""
    with parallel_kernel_entry():
        if (
            not isinstance(X_cols, np.ndarray)
            or X_cols.ndim != 2
            or X_cols.shape[1] == 0
            or getattr(_MEMO_OFF, "on", False)
            or os.environ.get("MLFRAME_COLUMN_MI_MEMO", "1") == "0"
        ):
            return _plugin_mi_classif_batch_dispatch_uncached(X_cols, y, n_bins, rank_binning=rank_binning)
        from mlframe.utils.disk_cache import hash_array_content

        y_arr = np.ascontiguousarray(y)
        base = (hash_array_content(y_arr), int(n_bins), str(X_cols.dtype), int(X_cols.shape[0]), bool(rank_binning))
        if X_cols.dtype.itemsize in (4, 8) and X_cols.dtype.kind == "f":
            # the columns are fingerprinted in place by one parallel pass over the matrix (a copy of each strided column cost more than the scoring it saves)
            import numba

            from ._column_fingerprints_ktc import column_fingerprints_auto as column_fingerprints
            from ._numba_utils_root_decision import column_fingerprints_numpy

            scan = None
            if not numba.config.DISABLE_JIT:
                # the four 32-bit lanes of the shared column scan (raw words in row order, as the fingerprints): its 32-bit multiplies vectorise, the 64-bit FNV chains do not
                # (7 to 9 ms against 25 ms for a 30000 x 559 block of the dominant-candidate screen)
                from ._frame_column_scan import scan_matrix

                scan = scan_matrix(X_cols)
            if scan is not None:
                lanes = scan.lanes.astype(np.uint64)
                fp = np.stack([lanes[:, 0] | (lanes[:, 1] << np.uint64(32)), lanes[:, 2] | (lanes[:, 3] << np.uint64(32))], axis=1)
            else:
                raw = np.ascontiguousarray(X_cols).view(np.uint32 if X_cols.dtype.itemsize == 4 else np.uint64)
                fp = column_fingerprints_numpy(raw) if numba.config.DISABLE_JIT else column_fingerprints(raw)
            keys: list = [(int(a), int(b), *base) for a, b in fp.tolist()]
        else:
            keys = [(hash_array_content(np.ascontiguousarray(X_cols[:, j])), *base) for j in range(X_cols.shape[1])]
        out = np.empty(len(keys), dtype=np.float64)  # Intentional float64: MI statistic vector, output contract kept f64
        missing = []
        with _COLUMN_MI_MEMO_LOCK:
            for j, key in enumerate(keys):
                hit = _COLUMN_MI_MEMO.get(key)
                if hit is None:
                    missing.append(j)
                else:
                    out[j] = hit
        if missing:
            sub = X_cols if len(missing) == len(keys) else take_columns(X_cols, missing)
            # Intentional float64: MI statistic vector, output contract kept f64
            fresh = np.asarray(_plugin_mi_classif_batch_dispatch_uncached(sub, y, n_bins, rank_binning=rank_binning), dtype=np.float64)
            out[missing] = fresh
            with _COLUMN_MI_MEMO_LOCK:
                if len(_COLUMN_MI_MEMO) + len(missing) > _COLUMN_MI_MEMO_MAX:
                    _COLUMN_MI_MEMO.clear()
                for j, v in zip(missing, fresh):
                    _COLUMN_MI_MEMO[keys[j]] = float(v)
        return out


def _plugin_mi_classif_batch_dispatch_uncached(X_cols: np.ndarray, y: np.ndarray, n_bins: int = 20, *, rank_binning: bool = False) -> np.ndarray:
    """Batch plug-in MI per column of ``X_cols`` against discrete ``y`` (``rank_binning``: the rank-binned host kernel only, never the edge-binned device one).

    see:func:`plugin_mi_classif_dispatch`'s matching docstring note - this does NOT route via the kernel tuning cache; it always falls through to a GROUND-TRUTH
    OVERRIDE returning the njit (prange CPU) backend, per real end-to-end measurements. Override via ``MLFRAME_MI_BACKEND`` env var.
    """
    with parallel_kernel_entry():
        # Lazy import of parent-resident helpers: ``.hermite_fe`` re-imports this sibling at its bottom, so a top-level ``from .hermite_fe import ...`` would create a
        # hard cycle the meta-test flags.
        from mlframe.feature_selection.filters.hermite_fe.shared import (
            CUDA_AVAILABLE as _CUDA_AVAILABLE,
        )
        from mlframe.feature_selection.filters.hermite_fe.shared import (
            plugin_mi_classif_batch_njit as _plugin_mi_classif_batch_njit_jit,
        )

        from ._gpu_policy import gpu_globally_disabled
        from ._plugin_mi_numpy_twin import plugin_mi_classif_batch_numpy as _plugin_mi_classif_batch_numpy

        def _plugin_mi_batch_by_backend(X, y, nb):
            """The njit kernel when numba compiles, else its numpy twin (identical binning; checked by the equivalence test)."""
            import numba

            if numba.config.DISABLE_JIT:
                return _plugin_mi_classif_batch_numpy(X, y, nb)
            return _plugin_mi_classif_batch_njit_jit(X, y, nb)

        forced = os.environ.get("MLFRAME_MI_BACKEND", "")
        if forced == "njit" or rank_binning:  # the device kernel bins at percentile edges, which a rank-binning caller must not get
            return np.asarray(_plugin_mi_batch_by_backend(X_cols, y, n_bins))
        # Honor the global GPU off-switch (MLFRAME_DISABLE_GPU / CUDA_VISIBLE_DEVICES="") - cupy's own device detection ignores both, so without this a CPU-only /
        # weak-GPU run still routes this HOT batched orth-FE MI to cupy (37% of a 300k fit: cupy argsort + GPU-sync sleep, CPU idle). An explicit MLFRAME_MI_BACKEND=cuda
        # still wins (handled above / below).
        if forced == "cuda":
            if _CUDA_AVAILABLE:
                return np.asarray(_plugin_mi_classif_batch_cuda(X_cols, y, n_bins))
            return np.asarray(_plugin_mi_batch_by_backend(X_cols, y, n_bins))
        if not _CUDA_AVAILABLE or gpu_globally_disabled():
            return np.asarray(_plugin_mi_batch_by_backend(X_cols, y, n_bins))
        # GROUND-TRUTH OVERRIDE: this batched FE-MI path defaults to njit regardless of the per-call tuner.
        # The tuner sweep was upgraded to measure BOTH backends under realistic joblib worker-thread CONTENTION
        # (_run_sweep_mi_classif_dispatch) - and that DID surface a 5-7x cuda contention penalty (n=100k k=20:
        # solo 34ms vs contended 135ms). But even the contended microbench still under-counts this path by ~5x vs the real fit: it (a) reuses a warm GPU buffer while
        # production allocates a FRESH engineered candidate array every call (cudaMalloc churn + fresh H2D/D2H), (b) runs MI in isolation while production interleaves the
        # GPU-CMI redundancy kernel on the same device, and (c) inflates the contended-njit baseline via prange oversubscription absent from the real FE call pattern.
        # Net: the tuner says "cuda" at n>=100k yet the ground-truth end-to-end fit is njit 3x faster (114 vs 368s, 1.6 vs 5.0 GB peak, byte-identical selection on the
        # canonical 5-feature/n=100k fit). An isolated MI microbench cannot model the full pipeline, so we trust the end-to-end measurement. The principled way to
        # actually WIN on GPU here is to make FE candidates GPU-RESIDENT (eliminating the per-call H2D/D2H the microbench omits) - the larger matrix-native FE replatform,
        # tracked separately. MLFRAME_MI_BACKEND=cuda forces GPU (handled above) for a caller whose own end-to-end profile shows it.
        # bench-rejected (2026-07-06): the 1M-wellbore .prof attributes 65.6s tottime to THIS dispatch frame, but that is cProfile mis-attribution - numba's compiled C
        # body of _plugin_mi_classif_batch_njit has no python frame, so its compute time rolls into this plain-python caller's tottime. Isolated wrapper routing (the 2
        # cached imports + 2 env reads + gpu_globally_disabled + shape) = 10.1 us/call -> 0.075% at the real ~157-call F2 count; full-vs-njit A/B aggregate -0.78%
        # (noise). COMPUTE-FLOOR: no wrapper/wasted-work/hoist win here; see _benchmarks/bench_plugin_mi_batch_dispatch_overhead.py for the numbers.
        from ._plugin_mi_batch_ktc import use_device_plugin_mi_batch

        if X_cols.ndim == 2 and use_device_plugin_mi_batch(int(X_cols.shape[0]), int(X_cols.shape[1])):
            return np.asarray(_plugin_mi_classif_batch_cuda(X_cols, y, n_bins))
        return np.asarray(_plugin_mi_batch_by_backend(X_cols, y, n_bins))


# The x column is read as ``{REAL}`` (float or double) and every operation runs in double, so a column uploaded in the criterion dtype needs no float64 copy; the
# coefficients and the output stay double. One kernel per (basis, real) is compiled on first use.
_POLYEVAL_KERNEL_SRC = {
    "hermite": (
        r"""
extern "C" __global__
void hermeval_kernel(const {REAL}* __restrict__ x,
                     const {ACC}* __restrict__ c,
                     int nc, int n,
                     {ACC}* __restrict__ out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    {ACC} xi = ({ACC})x[i];
    if (nc == 0) { out[i] = 0.0; return; }
    if (nc == 1) { out[i] = c[0]; return; }
    {ACC} p_prev = 1.0, p_curr = xi;
    {ACC} s = c[0] + c[1] * p_curr;
    for (int k = 2; k < nc; ++k) {
        {ACC} p_next = xi * p_curr - ({ACC})(k - 1) * p_prev;
        s += c[k] * p_next;
        p_prev = p_curr; p_curr = p_next;
    }
    out[i] = s;
}
""",
        "hermeval_kernel",
    ),
    "legendre": (
        r"""
extern "C" __global__
void legval_kernel(const {REAL}* __restrict__ x,
                    const {ACC}* __restrict__ c,
                    int nc, int n,
                    {ACC}* __restrict__ out)
{
    // 1 / k for the recurrence, divided once per block instead of once per element and degree (an {ACC} division is tens of instructions on a card with a 1:32 FP64 rate); same correctly rounded value
    __shared__ {ACC} rk[64];
    for (int q = threadIdx.x; q < 64; q += blockDim.x) rk[q] = q > 0 ? 1.0 / ({ACC})q : 0.0;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    {ACC} xi = ({ACC})x[i];
    if (nc == 0) { out[i] = 0.0; return; }
    if (nc == 1) { out[i] = c[0]; return; }
    {ACC} p_prev = 1.0, p_curr = xi;
    {ACC} s = c[0] + c[1] * p_curr;
    for (int k = 2; k < nc; ++k) {
        {ACC} inv_k = (k < 64) ? rk[k] : 1.0 / ({ACC})k;
        {ACC} p_next = (({ACC})(2 * k - 1) * xi * p_curr - ({ACC})(k - 1) * p_prev) * inv_k;
        s += c[k] * p_next;
        p_prev = p_curr; p_curr = p_next;
    }
    out[i] = s;
}
""",
        "legval_kernel",
    ),
    "chebyshev": (
        r"""
extern "C" __global__
void chebval_kernel(const {REAL}* __restrict__ x,
                     const {ACC}* __restrict__ c,
                     int nc, int n,
                     {ACC}* __restrict__ out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    {ACC} xi = ({ACC})x[i];
    if (nc == 0) { out[i] = 0.0; return; }
    if (nc == 1) { out[i] = c[0]; return; }
    {ACC} p_prev = 1.0, p_curr = xi;
    {ACC} s = c[0] + c[1] * p_curr;
    for (int k = 2; k < nc; ++k) {
        {ACC} p_next = 2.0 * xi * p_curr - p_prev;
        s += c[k] * p_next;
        p_prev = p_curr; p_curr = p_next;
    }
    out[i] = s;
}
""",
        "chebval_kernel",
    ),
    "laguerre": (
        r"""
extern "C" __global__
void lagval_kernel(const {REAL}* __restrict__ x,
                    const {ACC}* __restrict__ c,
                    int nc, int n,
                    {ACC}* __restrict__ out)
{
    // 1 / k for the recurrence, divided once per block instead of once per element and degree (an {ACC} division is tens of instructions on a card with a 1:32 FP64 rate); same correctly rounded value
    __shared__ {ACC} rk[64];
    for (int q = threadIdx.x; q < 64; q += blockDim.x) rk[q] = q > 0 ? 1.0 / ({ACC})q : 0.0;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    {ACC} xi = ({ACC})x[i];
    if (nc == 0) { out[i] = 0.0; return; }
    if (nc == 1) { out[i] = c[0]; return; }
    {ACC} p_prev = 1.0, p_curr = 1.0 - xi;
    {ACC} s = c[0] + c[1] * p_curr;
    for (int k = 2; k < nc; ++k) {
        {ACC} inv_k = (k < 64) ? rk[k] : 1.0 / ({ACC})k;
        {ACC} p_next = ((({ACC})(2 * k - 1) - xi) * p_curr - ({ACC})(k - 1) * p_prev) * inv_k;
        s += c[k] * p_next;
        p_prev = p_curr; p_curr = p_next;
    }
    out[i] = s;
}
""",
        "lagval_kernel",
    ),
}

_CUDA_KERNELS: dict = {}  # basis -> kernel reading x as {ACC} (the historical entry point)
_CUDA_KERNELS_BY_REAL: dict = {}  # (basis, "float" | "{ACC}") -> kernel
_CUDA_KERNELS_LOCK = threading.Lock()


def _polyeval_kernel(basis: str, real: str):
    """The polynomial-evaluation RawKernel of ``basis`` whose x pointer is ``real`` (``"float"`` or ``"double"``), compiled once."""
    key = (basis, real)
    kernel = _CUDA_KERNELS_BY_REAL.get(key)
    if kernel is not None:
        return kernel
    import cupy as cp

    src, name = _POLYEVAL_KERNEL_SRC[basis]
    kernel = cp.RawKernel(
        src.replace("{REAL}", real).replace("{ACC}", "double"), name
    )  # Intentional float64: the recurrences accumulate in double for every x dtype (high-degree terms lose digits in float)
    with _CUDA_KERNELS_LOCK:
        return _CUDA_KERNELS_BY_REAL.setdefault(key, kernel)


def _ensure_cuda_kernels():
    """Lazy-compile the double-x CUDA RawKernels on first use."""
    # Lazy import of parent-resident helpers: ``.hermite_fe`` re-imports this sibling at its bottom, so a top-level ``from .hermite_fe import ...`` would create a
    # hard cycle the meta-test flags.
    from mlframe.feature_selection.filters.hermite_fe.shared import CUDA_AVAILABLE as _CUDA_AVAILABLE

    if _CUDA_KERNELS or not _CUDA_AVAILABLE:
        return
    _kernels = {basis: _polyeval_kernel(basis, "double") for basis in _POLYEVAL_KERNEL_SRC}
    # Publish all kernels in one step: a thread that saw a half-filled dict would pass the emptiness check above and then miss a kernel that was still compiling.
    with _CUDA_KERNELS_LOCK:
        if not _CUDA_KERNELS:
            _CUDA_KERNELS.update(_kernels)
