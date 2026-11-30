"""GPU-accelerated batch metrics for ``mlframe.metrics.core``.

Split out from ``core.py`` to keep that file below the 1k-line monolith
threshold. Behaviour preserved bit-for-bit; every moved symbol is
re-exported from ``core`` so existing
``from mlframe.metrics.core import compute_batch_aucs`` (and the other
moved names) imports continue to work.

What lives here:
  - Constants + sentinels: ``_GPU_BATCH_THRESHOLD_N`` /
    ``_GPU_BATCH_THRESHOLD_M``, ``_GPU_AVAILABLE``,
    ``_NUMBA_CUDA_AVAILABLE``, ``_CUPY_SSE_PER_COL``,
    ``_NUMBA_RMSE_KERNEL``.
  - Probes: ``set_gpu_thresholds``, ``is_gpu_metrics_available``,
    ``_is_numba_cuda_available``, ``_require_cupy``.
  - Kernel factories: ``_get_cupy_sse_kernel``, ``_get_numba_rmse_kernel``.
  - GPU primitives: ``gpu_multiple_rmse_scores``,
    ``gpu_multiple_roc_auc_scores``, ``gpu_multiple_pr_auc_scores``.
  - CPU/GPU auto-dispatchers: ``_normalize_scores_2d``,
    ``compute_batch_rmse``, ``compute_batch_aucs``, ``_resolve_backend``.

GPU batch metrics vectorize RMSE / ROC-AUC / PR-AUC across multiple
prediction columns. cupy is optional - the helpers raise a clear
ImportError when missing and callers fall back to CPU (see
``compute_batch_aucs`` / ``compute_batch_rmse`` dispatchers). Below
N=100k the CPU/numba path wins (kernel-launch and host->device transfer
dominate sub-ms workloads).
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _device_error_classes() -> tuple:
    """Exception classes of a genuine cupy/device fault, so a dispatcher can fall back to CPU on an actual
    GPU failure (OOM, driver fault) while letting a real bug (``TypeError``, a shape ``ValueError``, ...)
    surface. Includes the plain built-in ``MemoryError`` -- cupy's thrust-backed ``argsort`` (the ROC/PR-AUC
    sort) raises that directly on a bad allocation rather than ``cupy.cuda.memory.OutOfMemoryError``, so
    omitting it would miss the exact failure this helper exists to catch. Mirrors
    ``_orth_mi_backends._device_error_classes``; kept local here (not shared) per this project's existing
    one-helper-per-module convention for this exact function."""
    _dev_errs: list = [MemoryError]
    try:
        import cupy as _cp_e

        _dev_errs.append(_cp_e.cuda.runtime.CUDARuntimeError)
        _dev_errs.append(_cp_e.cuda.memory.OutOfMemoryError)
    except Exception as _e_dev_errs:  # nosec B110 - optional dependency import guard
        logger.debug("Could not register cupy device-error classes (%s); GPU-specific errors won't be distinguished from generic failures", _e_dev_errs)
    return tuple(e for e in _dev_errs if isinstance(e, type) and issubclass(e, BaseException))


# Default crossover thresholds. Tunable via ``set_gpu_thresholds(...)``.
#
# ``_GPU_BATCH_THRESHOLD_M = 5`` (was 1) so binary-classification single-target callers
# (M=1) stay on the numba CPU path. The GPU AUC kernels carry ~1-3 s of cupy compile +
# host<->device transfer overhead per call and contain a Python loop over M columns
# inside ``gpu_multiple_roc_auc_scores``; below M=5 the per-column ``fast_aucs`` numba
# path wins decisively (~10x at N=1M, M=1 in fuzz iter#194). The
# ``gpu_multiple_*_auc_scores`` docstrings document "Use when N >= 100k AND M >= 5";
# the threshold previously contradicted that guidance, dispatching GPU for every binary
# classifier and inflating ``compute_batch_aucs`` to ~32 s of the ~55 s suite wall on a
# 1M-row binary classification run.
_GPU_BATCH_THRESHOLD_N: int = 100_000
_GPU_BATCH_THRESHOLD_M: int = 5

# Sentinels: None = unchecked, True/False = cached result.
_GPU_AVAILABLE: Optional[bool] = None
# The kernel tuning cache, loaded once per process: every RMSE call used to re-read it (audit 25-F36). A failed load is not cached,
# so it is retried on the next call, as before.
_KERNEL_TUNING_CACHE: Any = None

# numba.cuda used by the RMSE fast-path; cupy ReductionKernel stays as fallback when
# numba CUDA isn't usable (no toolkit, mismatched runtime, etc.).
_NUMBA_CUDA_AVAILABLE: Optional[bool] = None


def set_gpu_thresholds(*, n: Optional[int] = None, m: Optional[int] = None) -> None:
    """Override the (N, M) thresholds that gate GPU dispatch in ``compute_batch_aucs`` / ``compute_batch_rmse``. Pass ``None`` to leave a threshold unchanged. For tests / benchmarking only - production callers should let auto-dispatch handle this."""
    global _GPU_BATCH_THRESHOLD_N, _GPU_BATCH_THRESHOLD_M
    if n is not None:
        _GPU_BATCH_THRESHOLD_N = int(n)
    if m is not None:
        _GPU_BATCH_THRESHOLD_M = int(m)


_GPU_PROBE_TIMEOUT_S: float = 20.0


_GPU_PROBE_LOCK = threading.Lock()


def is_gpu_metrics_available() -> bool:
    """Whether the GPU metric path is usable; the probe runs once under a lock so concurrent first callers agree."""
    if _GPU_AVAILABLE is not None:
        return _GPU_AVAILABLE
    with _GPU_PROBE_LOCK:
        if _GPU_AVAILABLE is not None:
            return _GPU_AVAILABLE
        return _probe_gpu_metrics_available()


def _probe_gpu_metrics_available() -> bool:
    """True iff cupy is importable AND a CUDA device is visible AND a small reduction kernel actually compiles via NVRTC.

    The NVRTC compile probe is essential: cupy can import cleanly and report
    devices on hosts with renamed/mismatched cublas/nvrtc DLLs, then crash
    later inside ``_SimpleReductionKernel._get_function`` with a RecursionError
    when its softlink-retry path re-enters itself (observed on a full-suite run
    after renaming cublas64_11.dll to unblock torch).

    On some misconfigured hosts (no NVIDIA driver but a CUDA runtime lib still
    present, or a stuck GPU) the underlying ``cudaGetDeviceCount`` call can
    HANG indefinitely rather than raise -- ``except Exception`` never triggers
    for a hang, only for a raised error (observed on a GPU-less CI runner: this
    probe blocked past pytest-timeout's 300s per-test cap since it runs from a
    session-scoped conftest fixture, then cascaded a "Timeout" failure onto
    every subsequent test in that worker since the session fixture's cached
    failure is reported, unretried, for the rest of the session). The actual
    probe runs on a daemon thread with a bounded join so a driver hang costs
    at most ``_GPU_PROBE_TIMEOUT_S`` once, never the whole session.

    A definite answer is cached after the first call; a transient probe failure (``except Exception``) is not cached and the next call probes again.
    """
    global _GPU_AVAILABLE
    if _GPU_AVAILABLE is not None:
        return _GPU_AVAILABLE
    import threading

    result: dict = {}

    def _probe():
        """Run the actual cupy device-count + NVRTC compile check on a daemon thread so a driver hang can be bounded by a join timeout from the caller."""
        try:
            import cupy as cp

            if cp.cuda.runtime.getDeviceCount() < 1:
                result["available"] = False
                return
            # NVRTC compile probe - mirrors _utils.is_gpu_available().
            _ = cp.asarray([1.0], dtype=cp.float32).sum().item()
            result["available"] = True
        except ImportError as e:
            # cupy genuinely absent: a fact about the install, so caching it for the process is correct.
            logger.debug("cupy not importable, GPU metrics unavailable: %s", e)
            result["available"] = False
        except Exception as e:  # nosec B110 - best-effort/optional path
            # Anything else is not a fact about the machine: a concurrent process holding the device, a CUDA
            # OOM at probe time, a WDDM TDR reset, a driver hiccup. Latching on the first of those cost the
            # whole run -- this module's own header measures the CPU path at ~32s of a ~55s suite wall -- and
            # said so only at debug. Report it, and leave the cache unset so the next call re-probes.
            logger.warning("cupy GPU availability probe failed transiently (%s: %s); will re-probe rather than disabling GPU metrics for the process", type(e).__name__, e)
            result["transient"] = True

    probe_thread = threading.Thread(target=_probe, daemon=True)
    probe_thread.start()
    probe_thread.join(timeout=_GPU_PROBE_TIMEOUT_S)
    if probe_thread.is_alive():
        # Driver call hung past the bound -- treat as unavailable and never wait on this
        # leaked daemon thread again; cached False makes every later call an instant no-op.
        logger.debug("cupy GPU availability probe hung past %.0fs; treating GPU as unavailable", _GPU_PROBE_TIMEOUT_S)
        _GPU_AVAILABLE = False
        return False
    if result.get("transient"):
        # Deliberately NOT cached: re-probing costs one fast raise, while a wrong latch costs the run.
        return False
    _GPU_AVAILABLE = bool(result.get("available", False))
    return _GPU_AVAILABLE


def reset_gpu_metrics_probe() -> None:
    """Clear the cached GPU-availability flags so the next call re-probes.

    Mirrors ``feature_engineering.transformer._utils.reset_gpu_probe``. Production callers should not need
    it -- the per-process cache is intentional for a genuine absence -- but a test that monkeypatches cupy,
    or a caller that has just resolved a device problem, has no other way back.
    """
    global _GPU_AVAILABLE, _NUMBA_CUDA_AVAILABLE
    _GPU_AVAILABLE = None
    _NUMBA_CUDA_AVAILABLE = None


def _is_numba_cuda_available() -> bool:
    """Probe numba.cuda once. Cached."""
    global _NUMBA_CUDA_AVAILABLE
    if _NUMBA_CUDA_AVAILABLE is not None:
        return _NUMBA_CUDA_AVAILABLE
    try:
        from numba import cuda

        if cuda.is_available():
            _NUMBA_CUDA_AVAILABLE = True
            return True
    except ImportError as e:
        # numba genuinely absent: a fact about the install, so caching it for the process is correct.
        logger.debug("numba not importable, numba.cuda metrics kernels unavailable: %s", e)
        _NUMBA_CUDA_AVAILABLE = False
        return False
    except Exception as e:  # nosec B110 - best-effort/optional path
        # `cuda.is_available()` initialises a CUDA context, which faults for reasons that are moments rather
        # than facts: another process holding the device, a driver reset, an NVRTC hiccup. Caching the first
        # one puts every later metrics call in this process on the CPU kernels, with a debug line as the only
        # trace. Left uncached so the next call re-probes -- the same line already drawn for the cupy probe
        # in this module and for its siblings in _core_auc_brier and transformer/_utils.
        logger.warning("numba.cuda availability probe failed transiently (%s: %s); will re-probe rather than pinning metrics to the CPU kernels", type(e).__name__, e)
        return False
    # `cuda.is_available()` returned False without raising: a genuine, stable 'no visible device' answer.
    _NUMBA_CUDA_AVAILABLE = False
    return False


def _require_cupy():
    """Lazy cupy import; raise ImportError with install hint if missing."""
    try:
        import cupy as cp

        return cp
    except ImportError as e:
        raise ImportError("GPU metrics require cupy. Install for your CUDA version, e.g. " "`pip install cupy-cuda12x` (CUDA 12) or `cupy-cuda11x` (CUDA 11).") from e


# Cached cupy ReductionKernel for fused (y-p)**2 sum-per-col, avoids materialising
# the (y-p)**2 intermediate. Bit-equivalent to numpy. Used as fallback when
# numba.cuda is unavailable.
_CUPY_SSE_PER_COL = None
_NUMBA_RMSE_KERNEL = None


def _get_cupy_sse_kernel():
    """Build (or return cached) cupy ReductionKernel for SSE per column."""
    global _CUPY_SSE_PER_COL
    if _CUPY_SSE_PER_COL is None:
        cp = _require_cupy()
        _CUPY_SSE_PER_COL = cp.ReductionKernel(
            in_params="float64 y, float64 p",
            out_params="float64 z",
            map_expr="(y - p) * (y - p)",
            reduce_expr="a + b",
            post_map_expr="z = a",
            identity="0.0",
            name="mlframe_sse_per_col",
        )
    return _CUPY_SSE_PER_COL


_MAX_GRID_Y = 65535


def column_slabs(n_cols: int, limit: int) -> list:
    """``[(start, stop), ...]`` column slabs of at most ``limit`` columns; the column index rides on gridDim.y, which CUDA caps at 65535."""
    step = max(1, int(limit))
    return [(c, min(c + step, int(n_cols))) for c in range(0, int(n_cols), step)]


def _get_numba_rmse_kernel():
    """Build (or return cached) numba.cuda kernel that computes per-block, per-column SSE via atomic.add. Final reduction + sqrt happens in cupy."""
    global _NUMBA_RMSE_KERNEL
    if _NUMBA_RMSE_KERNEL is None:
        from numba import cuda

        @cuda.jit
        def _rmse_partial_sum(y, p, partial, N, M):
            """CUDA kernel: accumulate per-block squared-error sums into ``partial[block, col]`` via atomic add, one thread per (row, column) pair."""
            # y: (N,) broadcast across M cols; p: (N, M); partial: (grid_x, M) per-block accumulator.
            j = cuda.blockIdx.y
            i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
            if j >= M or i >= N:
                return
            d = y[i] - p[i, j]
            cuda.atomic.add(partial, (cuda.blockIdx.x, j), d * d)

        _NUMBA_RMSE_KERNEL = _rmse_partial_sum
    return _NUMBA_RMSE_KERNEL


def gpu_multiple_rmse_scores(actual: Any, predicted: Any) -> Any:
    """Vectorized RMSE across columns on GPU.

    Computes ``sqrt(mean((actual - predicted)**2, axis=0))`` for an ``(N,)``
    or ``(N, M)`` ``actual`` and an ``(N, M)`` ``predicted``, returning
    ``(M,)`` RMSEs as a cupy array.

    Backend selection (auto):
      - ``numba.cuda`` kernel when available: fused (subtract, square,
        atomic-add) in one pass; per-block partials finalised by cupy.sum.
        NOT RUN-TO-RUN REPRODUCIBLE: ``cuda.atomic.add`` orders the within-block-row
        accumulation nondeterministically, so the same call on the same data returns a
        slightly different value each time (~1e-15). The CPU path IS reproducible, so a
        metric logged from this backend cannot be reproduced exactly by re-running it,
        and an exact-equality comparison against a stored value will fail. If that
        matters, accumulate into shared memory per block and do one atomic per block.
      - ``cupy.ReductionKernel`` fallback: fuses subtract+square+reduce into
        one kernel pass, avoiding the ``(N, M)`` fp64 intermediate. Bit-
        equivalent to numpy.

    Use when N >= 100k. Below that the numpy path is faster. For automatic
    dispatch see ``compute_batch_rmse``.

    Inputs may be cupy or numpy arrays. Output is a cupy array; call
    ``cp.asnumpy(...)`` to bring back to host.
    """
    cp = _require_cupy()
    actual = cp.asarray(actual, dtype=cp.float64)
    predicted = cp.asarray(predicted, dtype=cp.float64)
    if predicted.ndim == 1:
        predicted = predicted[:, cp.newaxis]

    # numba.cuda fast-path expects 1-D y for broadcast; fall back to ReductionKernel for 2-D actual.
    can_use_numba = _is_numba_cuda_available() and actual.ndim == 1
    N = predicted.shape[0]
    M = predicted.shape[1]

    if can_use_numba:
        from numba import cuda

        kernel = _get_numba_rmse_kernel()
        # ``BLOCK_N`` was hardcoded at 256 (Ampere-tuned default; wrong on
        # Pascal at 128 and Hopper at 512+). Per
        # ``feedback_use_kernel_tuning_cache_for_gpu`` route through
        # ``kernel_tuning_cache`` so the dispatcher adapts to live HW. Fall
        # back to 256 when the cache helper is unavailable or no entry
        # exists for the live HW yet.
        try:
            _cache = _load_kernel_tuning_cache()
            _choice = _cache.lookup(
                "rmse_partial_sum",
                n_samples=int(N),
                n_cols=int(M),
            )
            BLOCK_N = int(_choice["block_n"]) if _choice and "block_n" in _choice else 256
        except Exception as e:
            # fallback: the kernel tuning cache is optional; without a hit the built-in block size 256 is used.
            logger.warning("kernel_tuning_cache lookup for rmse_partial_sum block_n failed, using the default 256: %s", e)
            BLOCK_N = 256
        grid_x = (N + BLOCK_N - 1) // BLOCK_N
        actual_nb = cuda.as_cuda_array(actual)
        sums = []
        for c0, c1 in column_slabs(M, _MAX_GRID_Y):
            partial = cp.zeros((grid_x, c1 - c0), dtype=cp.float64)
            kernel[(grid_x, c1 - c0), BLOCK_N](
                actual_nb,
                cuda.as_cuda_array(predicted[:, c0:c1]),
                cuda.as_cuda_array(partial),
                N,
                c1 - c0,
            )
            sums.append(cp.sum(partial, axis=0))
        return cp.sqrt((sums[0] if len(sums) == 1 else cp.concatenate(sums)) / N)

    if actual.ndim == 1:
        actual = actual[:, cp.newaxis]
    sse = _get_cupy_sse_kernel()(actual, predicted, axis=0)
    return cp.sqrt(sse / N)


def _gpu_binary_labels(actual: Any) -> Any:
    """The labels as {0, 1}, the same mapping the CPU AUC path applies: {-1, 1} or {1, 2} labels otherwise count as NaN here.

    A cupy array whose values already lie in [0, 1] (the overwhelmingly common case) is returned AS IS: only its min and max are read back, so the labels no longer take a
    device -> host -> device round trip on every call (25-F35). Any other cupy label set is mapped on the host, as before, and a host array stays on the host.
    """
    from ._auc_labels import _binary_labels_01

    if hasattr(actual, "get"):
        if actual.dtype.kind == "b" or actual.size == 0 or (float(actual.min()) >= 0 and float(actual.max()) <= 1):
            return actual
        return np.asarray(_binary_labels_01(actual.get()))
    return np.asarray(_binary_labels_01(np.asarray(actual)))


_ROC_BLOCK_ELEMENTS = 1 << 24  # elements (rows x columns) ranked per block: bounds the float64 temporaries of the rank computation


def _fractional_ranks_block(cp: Any, predicted: Any, order: Any) -> Any:
    """``(N, B)`` fractional ranks of the ``(N, B)`` block ``predicted`` given each column's ascending ``order``: equal values share the mean of the strict ranks they occupy.

    The columns are laid end to end in one flat array with a run boundary forced at each column start, so the runs of all columns come from one ``cumsum`` and one ``where``
    (a run never spans two columns); the values are the ones a column-by-column computation gives.
    """
    n, b = predicted.shape
    pred_t = cp.ascontiguousarray(predicted.T)  # (B, N)
    order_t = cp.ascontiguousarray(order.T)
    flat = cp.take_along_axis(pred_t, order_t, axis=1).ravel()
    is_new = cp.empty(b * n, dtype=cp.bool_)
    is_new[0] = True
    is_new[1:] = flat[1:] != flat[:-1]
    is_new[::n] = True  # a new run at the start of every column
    run_id = cp.cumsum(is_new) - 1
    run_starts = cp.where(is_new)[0]
    run_sizes = cp.concatenate([run_starts[1:], cp.array([b * n])]) - run_starts
    # Average strict rank per run = the run's 0-based start in its column + (size + 1) / 2.
    avg_rank_per_run = (run_starts % n).astype(cp.float64) + (run_sizes + 1) / 2.0  # Intentional float64: rank sums need full precision
    ranks_flat = cp.empty(b * n, dtype=cp.float64)  # Intentional float64: rank sums need full precision
    ranks_flat[(order_t + (cp.arange(b, dtype=order_t.dtype) * n)[:, None]).ravel()] = avg_rank_per_run[run_id]
    return ranks_flat.reshape(b, n).T


def _load_kernel_tuning_cache() -> Any:
    """The process-wide KernelTuningCache, loaded on first use (audit 25-F36)."""
    global _KERNEL_TUNING_CACHE
    if _KERNEL_TUNING_CACHE is None:
        from pyutilz.performance.kernel_tuning.cache import KernelTuningCache

        _KERNEL_TUNING_CACHE = KernelTuningCache.load_or_create()
    return _KERNEL_TUNING_CACHE


def gpu_multiple_roc_auc_scores(actual: Any, predicted: Any) -> Any:
    """Vectorized ROC AUC across columns on GPU (cupy), tie-correct.

    Computes ROC AUC via Mann-Whitney U with fractional (average) ranks on
    tied scores, matching ``sklearn.metrics.roc_auc_score`` and
    ``mlframe.metrics.core.fast_roc_auc`` bit-for-bit on continuous data and
    within fp64 noise on tied data.

    Use when N >= 100k AND M >= 5. Below N=100k the per-column numba loop is
    faster. For automatic dispatch see ``compute_batch_aucs``.

    Args:
        actual: ``(N,)`` binary 0/1 labels (numpy or cupy).
        predicted: ``(N, M)`` per-column scores (numpy or cupy). Higher score
            = more likely positive.

    Returns:
        ``(M,)`` cupy array of AUCs. NaN for columns where the label column
        is degenerate (all 0 or all 1).

    Notes:
        The naive ``argsort(argsort(x))+1`` Mann-Whitney trick gives strict
        (not fractional) ranks on tied scores, producing ~1e-5 error vs
        sklearn on calibrated probability bins. This impl replaces the second
        argsort with a cumsum-based fractional-rank computation: O(N) vs
        O(N log N).
    """
    cp = _require_cupy()
    actual = cp.asarray(_gpu_binary_labels(actual))
    predicted = cp.asarray(predicted)
    if predicted.ndim == 1:
        predicted = predicted[:, cp.newaxis]

    N, M = predicted.shape
    n_pos = cp.sum(actual)
    n_neg = N - n_pos

    # Per-column fractional ranks: equal-value runs get the average of the strict ranks they occupy (e.g. three 0.5's at positions 4,5,6 all get rank 5).
    from mlframe.feature_selection.filters import shared as _safe_sort  # local: metrics must not import the filters package at module load
    order = _safe_sort.device_argsort(predicted, axis=0)
    ranks = cp.empty((N, M), dtype=cp.float64)
    # Columns are ranked in blocks: one set of array operations per block instead of about ten small ones per column. The block bounds the temporaries.
    block_cols = max(1, _ROC_BLOCK_ELEMENTS // max(1, N))
    for c0 in range(0, M, block_cols):
        c1 = min(M, c0 + block_cols)
        ranks[:, c0:c1] = _fractional_ranks_block(cp, predicted[:, c0:c1], order[:, c0:c1])

    aucs = (cp.sum(ranks[actual == 1, :], axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    # A column whose scores hold a NaN has no defined AUC: NaN, as the CPU batch path reports it, instead of an order-dependent number (audit 25-F34).
    nan_columns = cp.isnan(predicted).any(axis=0)
    aucs = cp.where(nan_columns, cp.nan, aucs)
    return aucs


def _average_precision_block(cp: Any, actual: Any, predicted: Any, orders: Any, total_pos: Any) -> Any:
    """Average precision of the ``B`` columns of ``predicted`` (N, B) whose descending sort orders are the rows of ``orders`` (B, N).

    One threshold per tie run: a position is a boundary iff its score differs from the next one's (the last always is). The previous
    boundary's recall is the previous entry of the flat boundary list (0 at a column's first), so the Riemann sum
    ``sum (R_n - R_prev) * P_n`` runs for all columns in one pass.
    """
    B, N = orders.shape
    cols = predicted.T
    sorted_scores = cp.take_along_axis(cols, orders, axis=1)
    cumtps = cp.cumsum(actual[orders], axis=1)
    idx = cp.arange(1, N + 1, dtype=cp.float64)
    precision = cumtps / idx
    recall = cumtps / total_pos
    boundary = cp.ones((B, N), dtype=cp.bool_)
    boundary[:, :-1] = sorted_scores[:, :-1] != sorted_scores[:, 1:]
    flat = cp.flatnonzero(boundary.ravel())  # every row ends on a boundary, so the flat list never joins two rows' runs
    recall_b = recall.ravel()[flat]
    prev = cp.empty_like(recall_b)
    prev[0] = 0.0
    prev[1:] = recall_b[:-1]
    prev[1:][(flat[1:] // N) != (flat[:-1] // N)] = 0.0  # the first boundary of each column anchors at recall 0
    contrib = cp.zeros(B * N, dtype=cp.float64)
    contrib[flat] = (recall_b - prev) * precision.ravel()[flat]
    return contrib.reshape(B, N).sum(axis=1)


def gpu_multiple_pr_auc_scores(actual: Any, predicted: Any) -> Any:
    """Vectorized PR AUC (Average Precision) across columns on GPU.

    Computes Riemann-sum AP matching ``sklearn.metrics.average_precision_score``
    and ``mlframe.metrics.core.fast_aucs`` bit-for-bit (verified <= 5.55e-17 on
    continuous and tied data).

    Algorithm: descending-sort by score, build cumulative-TP / FP arrays,
    detect tie-run boundaries (one threshold per run), sum
    ``(R_n - R_{n-1}) * P_n`` anchored at R_0 = 0.

    Use when N >= 100k AND M >= 5. PR AUC is the most GPU-friendly of the
    three metrics here: at 1M x 20 cols, GPU = 170 ms vs CPU loop = 2016 ms
    (**11.8x speedup**); at 5M x 5 cols, GPU = 213 ms vs CPU = 4141 ms
    (**19.5x speedup**). For automatic dispatch see ``compute_batch_aucs``.

    Args:
        actual: ``(N,)`` binary 0/1 labels.
        predicted: ``(N,)`` or ``(N, M)`` scores.

    Returns:
        ``(M,)`` cupy array of average-precision scores. NaN for
        single-class label columns (sklearn behavior would raise).
    """
    cp = _require_cupy()
    actual = cp.asarray(_gpu_binary_labels(actual)).astype(cp.float64)
    predicted = cp.asarray(predicted)
    if predicted.ndim == 1:
        predicted = predicted[:, cp.newaxis]

    N, M = predicted.shape
    aps = cp.empty(M, dtype=cp.float64)
    total_pos = cp.sum(actual)
    if total_pos == 0 or total_pos == N:
        # Single-class data -- AP is undefined for all columns.
        aps.fill(cp.nan)
        return aps

    from mlframe.feature_selection.filters import shared as _safe_sort  # local: metrics must not import the filters package at module load

    block_cols = max(1, _ROC_BLOCK_ELEMENTS // max(1, N))
    for c0 in range(0, M, block_cols):
        c1 = min(M, c0 + block_cols)
        orders = cp.empty((c1 - c0, N), dtype=cp.int64)
        for j in range(c0, c1):  # the sort stays per column (a flat two-pass sort is only 15% faster, see the KSG record); everything after it is one pass per block
            orders[j - c0] = _safe_sort.device_argsort(predicted[:, j], kind="stable")[::-1]  # descending
        aps[c0:c1] = _average_precision_block(cp, actual, predicted[:, c0:c1], orders, total_pos)
    return aps


# ----------------------------------------------------------------------------------------------------------------------------
# Auto-dispatching wrappers: pick GPU or CPU based on (N, M) + availability
# ----------------------------------------------------------------------------------------------------------------------------


def _normalize_scores_2d(y_score: np.ndarray) -> np.ndarray:
    """Promote ``(N,)`` -> ``(N, 1)``. Pass-through ``(N, M)``."""
    if y_score.ndim == 1:
        return y_score[:, np.newaxis]
    return y_score


def compute_batch_rmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    force_backend: Optional[str] = None,
) -> np.ndarray:
    """RMSE per column with auto GPU/CPU dispatch.

    Returns an ``(M,)`` numpy array (always host-side; the GPU result
    is copied back via ``cp.asnumpy``) so callers don't need to know
    which backend ran.

    Dispatch:
      - ``force_backend='gpu'``: always GPU (raises if cupy missing).
      - ``force_backend='cpu'``: always numpy reference.
      - ``None`` (default): GPU iff cupy + CUDA visible AND N >=
        ``_GPU_BATCH_THRESHOLD_N``; else CPU.
    """
    yt = np.asarray(y_true)
    yp = _normalize_scores_2d(np.asarray(y_pred))
    N = yp.shape[0]

    # Both backends accumulate in float64 and return the CALLER's dtype. They used to disagree in both:
    # the GPU upcast and returned float64 while the CPU reduced in the input's own dtype and returned
    # float32, so the same public call changed a caller's downstream container dtype depending on whether
    # a device happened to be available, and the two values sat 1.33e-08 apart on 2M float32 rows.
    # Widening only the ACCUMULATOR costs no copy of the (N, M) operands: `np.mean(dtype=...)` widens the
    # reduction, and the GPU path already upcast internally.
    # 33-F3: float floor, else two integer inputs would truncate the fractional RMSE to an integer.
    _out_dtype = np.result_type(yt.dtype, yp.dtype, np.float32)
    use_gpu = _resolve_backend(force_backend, N, yp.shape[1], "batch_rmse")
    if use_gpu:
        import cupy as cp  # lazy

        try:
            out = gpu_multiple_rmse_scores(yt, yp)
            return np.asarray(cp.asnumpy(out)).astype(_out_dtype, copy=False)
        except _device_error_classes() as e:
            # An explicit force_backend='gpu' means the caller wants GPU or an error, not a silent
            # degrade; auto-dispatch (the common case) falls back to the CPU reference below instead of
            # crashing the whole suite on a transient OOM/driver fault under VRAM pressure.
            if force_backend == "gpu":
                raise
            logger.warning("compute_batch_rmse: GPU dispatch failed (%s: %s); falling back to the CPU reference.", type(e).__name__, e)
    # CPU reference
    if yt.ndim == 1:
        yt = yt[:, np.newaxis]
    return np.asarray(np.sqrt(np.mean((yt - yp) ** 2.0, axis=0, dtype=np.float64))).astype(_out_dtype, copy=False)


def _mask_nan_score_columns(ys: np.ndarray, roc: np.ndarray, pr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``roc`` / ``pr`` with NaN written to every column whose scores contain a NaN."""
    bad = np.isnan(ys).any(axis=0)
    if bad.any():
        roc = np.array(roc, dtype=np.float64, copy=True)
        pr = np.array(pr, dtype=np.float64, copy=True)
        roc[bad] = np.nan
        pr[bad] = np.nan
    return roc, pr


def compute_batch_aucs(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    force_backend: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Both ROC AUC and PR AUC per column, auto GPU/CPU dispatch.

    A score column holding any NaN yields NaN for both AUCs on either backend: the kernels would otherwise rank the NaNs as one more tie run and return a
    finite number for a column that has no defined ranking.

    Returns ``(roc_aucs, pr_aucs)`` as host-side numpy arrays of shape
    ``(M,)``. NaNs are returned for label columns where ROC/PR is
    undefined (single-class).

    Dispatch policy: same as ``compute_batch_rmse`` -- GPU when
    ``cupy`` is present, a CUDA device is visible, and N exceeds the
    threshold (default 100k). Override via ``force_backend``.
    """
    yt = np.asarray(y_true)
    ys = _normalize_scores_2d(np.asarray(y_score))
    N, M = ys.shape

    use_gpu = _resolve_backend(force_backend, N, M, "batch_aucs")
    if use_gpu:
        import cupy as cp  # lazy

        try:
            if yt.ndim == 2:
                # The GPU kernels take one 1-D label vector for all score columns (they pool the positive count over a label matrix), so a
                # per-column label matrix is scored one column at a time, as the CPU loop does.
                rocs, prs = [], []
                for j in range(M):
                    rocs.append(cp.asnumpy(gpu_multiple_roc_auc_scores(yt[:, j], ys[:, j : j + 1])))
                    prs.append(cp.asnumpy(gpu_multiple_pr_auc_scores(yt[:, j], ys[:, j : j + 1])))
                return _mask_nan_score_columns(ys, np.concatenate(rocs), np.concatenate(prs))
            roc = cp.asnumpy(gpu_multiple_roc_auc_scores(yt, ys))
            pr = cp.asnumpy(gpu_multiple_pr_auc_scores(yt, ys))
            return _mask_nan_score_columns(ys, roc, pr)
        except _device_error_classes() as e:
            # See compute_batch_rmse's identical guard: force_backend='gpu' still raises, auto-dispatch
            # falls back instead of crashing the whole suite. Found live via a 2M-row fuzz-optimization
            # profiling run (combo c0685): cupy's thrust-backed argsort raised a plain MemoryError under
            # VRAM pressure and this function had NO fallback at all, aborting the entire training suite.
            if force_backend == "gpu":
                raise
            logger.warning("compute_batch_aucs: GPU dispatch failed (%s: %s); falling back to the CPU reference.", type(e).__name__, e)
    # CPU loop over per-column ``fast_aucs`` (returns roc, pr in one pass).
    # ``fast_aucs`` lives in ``core`` and is imported lazily here to
    # sidestep the core <-> _gpu_metrics circular dependency.
    from .core import fast_aucs as _fast_aucs

    roc = np.empty(M, dtype=np.float64)
    pr = np.empty(M, dtype=np.float64)
    # A (N, M) label matrix carries one label column per score column; ``fast_aucs`` takes one 1-D label vector.
    per_column_labels = yt.ndim == 2
    for j in range(M):
        roc[j], pr[j] = _fast_aucs(yt[:, j] if per_column_labels else yt, ys[:, j])
    return _mask_nan_score_columns(ys, roc, pr)


def _resolve_backend(force: Optional[str], N: int, M: int, kernel_name: str = "batch_rmse") -> bool:
    """Return True iff the GPU path should be used. ``force`` may be
    ``'gpu'`` / ``'cpu'`` / ``None``. For ``None`` (auto) the per-host
    kernel_tuning_cache decides GPU-vs-CPU for this ``kernel_name`` at
    ``(N, M)`` -- the old hardcoded ``_GPU_BATCH_THRESHOLD_*`` is the
    measurement-backed fallback."""
    if force == "gpu":
        if not is_gpu_metrics_available():
            raise RuntimeError("compute_batch_*: force_backend='gpu' but no GPU is " "available (cupy missing or no CUDA device).")
        return True
    if force == "cpu":
        return False
    if force is not None:
        raise ValueError(f"force_backend must be 'gpu', 'cpu', or None; got {force!r}")
    if not is_gpu_metrics_available():
        return False
    return _batch_metric_backend_choice(kernel_name, int(N), int(M)) == "gpu"


# ----- per-host GPU-vs-CPU tuning for the batch-metric dispatchers -----
# RMSE (cheap elementwise) and AUC (sort-heavy) have DIFFERENT crossovers, so
# they tune as separate kernels. Inputs are host-resident (eval feeds host
# arrays) -> no residency axis. The old _GPU_BATCH_THRESHOLD_* (N>=100k AND
# M>=5) is the measurement-backed fallback.
# Grid bounded so the one-time AUCS sweep stays reasonable: its CPU reference
# loops fast_aucs over M columns (O(M * N log N)), so huge N*M cells are avoided.
# The catch-all region extrapolates the largest-cell winner beyond the grid.
_BATCH_METRIC_SWEEP_N = [50_000, 200_000, 1_000_000]
_BATCH_METRIC_SWEEP_M = [1, 5, 20]
_BATCH_METRIC_SALT = 1


def _make_batch_metric_inputs(dims: dict):
    """``(y_true, y_pred)`` at ``dims['n_samples']`` rows x ``dims['n_targets']``
    columns. Binary labels (valid for ROC/PR; rmse timing is label-agnostic)."""
    rng = np.random.default_rng(0)
    N = int(dims["n_samples"])
    M = int(dims["n_targets"])
    y_true = rng.integers(0, 2, size=N).astype(np.float64)
    y_pred = rng.random((N, M))
    return (y_true, y_pred)


def _run_batch_metric_sweep(metric: str) -> list:
    """Full (n_samples x n_targets) grid sweep, cpu vs gpu, fastest equivalent per
    cell. ``metric`` in {"rmse", "aucs"}. Both backends agree to ~1e-9 (the GPU
    primitives match the CPU reference bit-for-bit on continuous data)."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    def _cpu(y_true, y_pred):
        """Reference CPU implementation of the sweep's metric (per-column RMSE or ROC-AUC), used as the ``equiv`` baseline the GPU variant is checked against."""
        if metric == "rmse":
            yt = y_true[:, np.newaxis] if y_true.ndim == 1 else y_true
            return np.sqrt(np.mean((yt - y_pred) ** 2.0, axis=0))
        from .core import fast_aucs as _fast_aucs

        m = y_pred.shape[1]
        roc = np.empty(m, dtype=np.float64)
        for j in range(m):
            roc[j], _pr = _fast_aucs(y_true, y_pred[:, j])
        return roc

    variants = {"cpu": _cpu}
    if is_gpu_metrics_available():

        def _gpu(y_true, y_pred):
            """GPU counterpart of ``_cpu``; for the AUC metric it also pays the full ROC+PR compute cost (mirroring real usage) while still returning only ROC for the equivalence check."""
            import cupy as cp

            if metric == "rmse":
                return cp.asnumpy(gpu_multiple_rmse_scores(y_true, y_pred))
            roc = cp.asnumpy(gpu_multiple_roc_auc_scores(y_true, y_pred))
            gpu_multiple_pr_auc_scores(y_true, y_pred)  # full roc+pr cost, return roc for equiv
            return roc

        variants["gpu"] = _gpu

    return list(
        sweep_backend_grid(
            variants,
            {"n_samples": _BATCH_METRIC_SWEEP_N, "n_targets": _BATCH_METRIC_SWEEP_M},
            _make_batch_metric_inputs,
            reference="cpu",
            repeats=3,
            equiv_rtol=1e-6,
            equiv_atol=1e-6,
        )
    )


def _batch_metric_fallback_choice(n_samples: int, n_targets: int) -> str:
    """Pre-sweep heuristic (the specs' dynamic fallback callable): the old N>=100k
    AND M>=5 threshold."""
    return "gpu" if (n_samples >= _GPU_BATCH_THRESHOLD_N and n_targets >= _GPU_BATCH_THRESHOLD_M) else "cpu"


def _batch_metric_backend_choice(kernel_name: str, N: int, M: int) -> str:
    """Per-host cpu/gpu choice for a batch-metric kernel at (N, M) via the matching
    spec's choose() (memoized per dims)."""
    spec = _BATCH_RMSE_SPEC if kernel_name == "batch_rmse" else _BATCH_AUCS_SPEC
    return str(spec.choose(n_samples=int(N), n_targets=int(M)))


# Register the two batch-metric dispatchers with the kernel-tuner registry so
# retune_all / mlframe-tune-kernels tune their per-host GPU-vs-CPU crossover.
# GPU-capable; CPU reference covered by salt. Inputs host-resident -> no residency.
from pyutilz.performance.kernel_tuning.registry import kernel_tuner

_BATCH_RMSE_SPEC = kernel_tuner(
    kernel_name="batch_rmse",
    variant_fns=(gpu_multiple_rmse_scores,),  # GPU primitive; CPU ref + edits covered by salt
    tuner=(lambda: _run_batch_metric_sweep("rmse")),
    axes={"n_samples": list(_BATCH_METRIC_SWEEP_N), "n_targets": list(_BATCH_METRIC_SWEEP_M)},
    fallback=_batch_metric_fallback_choice,  # callable (n_samples, n_targets) -> str
    gpu_capable=True,
    salt=_BATCH_METRIC_SALT,
    cli_label="batch_rmse",
)

_BATCH_AUCS_SPEC = kernel_tuner(
    kernel_name="batch_aucs",
    variant_fns=(gpu_multiple_roc_auc_scores, gpu_multiple_pr_auc_scores),
    tuner=(lambda: _run_batch_metric_sweep("aucs")),
    axes={"n_samples": list(_BATCH_METRIC_SWEEP_N), "n_targets": list(_BATCH_METRIC_SWEEP_M)},
    fallback=_batch_metric_fallback_choice,  # callable (n_samples, n_targets) -> str
    gpu_capable=True,
    salt=_BATCH_METRIC_SALT,
    cli_label="batch_aucs",
)
