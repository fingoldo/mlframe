"""Per-cell weighted moment sums in two fused passes, with the histogram kept in shared memory.

The scatter-add form (``resident_bincount``) fires one global-atomic scatter per moment - five launches per (pair, fold), every thread contending for the few dozen cell
addresses. Here pass 1 returns ``(count, sum)`` and pass 2 the centred ``(sum d^2, sum d^3, sum d^4)`` from one kernel each: every block accumulates into a shared-memory
histogram and merges it into the global one once. The arithmetic per row is the same expressions as the scatter form (``w``, ``v*w``, ``d2*w``, ``d2*d*w``, ``d2*d2*w``).
"""

from __future__ import annotations

from pyutilz.performance.gpu_hw_launch import block_size_for

import logging
import os
import threading
from typing import Any, Optional

import numpy as np

from mlframe.utils.log_throttle import log_throttle
from types import ModuleType

logger = logging.getLogger(__name__)

# Shared-memory budget (doubles) per block: 3 accumulators x n_cells must fit in 48 KB.
MAX_CELLS = 2048

_PASS1_SRC = r"""
// dtype-ok: Intentional float64, reviewed 2026-11-05: per-cell moments are double atomic accumulators whose results are compared with thresholds; the host passes double explicitly. Float shared atomics would move the thresholded statistics at ~1e-5, for 0.3 s of a 90 s fit (3.2% of kernel time): revisit with a selection-parity A/B.
extern "C" __global__ void cell_sums(const long long* codes, const double* v, const double* w, long long n, int nc, double* cnt_out, double* sum_out) {
    extern __shared__ double sh[];
    for (int i = threadIdx.x; i < 2 * nc; i += blockDim.x) sh[i] = 0.0;
    __syncthreads();
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        int c = (int)codes[i];
        double wi = w[i];
        atomicAdd(&sh[c], wi);
        atomicAdd(&sh[nc + c], v[i] * wi);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nc; i += blockDim.x) {
        atomicAdd(&cnt_out[i], sh[i]);
        atomicAdd(&sum_out[i], sh[nc + i]);
    }
}
"""

_PASS2_SRC = r"""
// dtype-ok: Intentional float64, reviewed 2026-11-05: per-cell moments are double atomic accumulators whose results are compared with thresholds; the host passes double explicitly. Float shared atomics would move the thresholded statistics at ~1e-5, for 0.3 s of a 90 s fit (3.2% of kernel time): revisit with a selection-parity A/B.
extern "C" __global__ void cell_centred(const long long* codes, const double* v, const double* w, const double* mean, long long n, int nc,
                                         double* cm2_out, double* cm3_out, double* cm4_out) {
    extern __shared__ double sh[];
    for (int i = threadIdx.x; i < 3 * nc; i += blockDim.x) sh[i] = 0.0;
    __syncthreads();
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        int c = (int)codes[i];
        double wi = w[i];
        double d = v[i] - mean[c];
        double d2 = d * d;
        atomicAdd(&sh[c], d2 * wi);
        atomicAdd(&sh[nc + c], d2 * d * wi);
        atomicAdd(&sh[2 * nc + c], d2 * d2 * wi);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nc; i += blockDim.x) {
        atomicAdd(&cm2_out[i], sh[i]);
        atomicAdd(&cm3_out[i], sh[nc + i]);
        atomicAdd(&cm4_out[i], sh[2 * nc + i]);
    }
}
"""

_KERNELS: Optional[tuple] = None
_UNAVAILABLE = False

def _kernels(cp) -> Optional[tuple]:
    """Compile (once) the two kernels; ``None`` when the device cannot build them (shared-memory double atomics need compute capability 6.0)."""
    global _KERNELS, _UNAVAILABLE
    if _KERNELS is not None or _UNAVAILABLE:
        return _KERNELS
    try:
        _KERNELS = (cp.RawKernel(_PASS1_SRC, "cell_sums"), cp.RawKernel(_PASS2_SRC, "cell_centred"))
        _KERNELS[0].compile()
        _KERNELS[1].compile()
    except ImportError as exc:
        _KERNELS = None
        _UNAVAILABLE = True  # a missing toolkit stays missing for the process
        logger.warning("fused cell-moment kernels unavailable (%s: %s); per-cell moments use the slower scatter-add form for this process", type(exc).__name__, exc)
    except Exception as exc:
        # A transient failure (allocation, driver reset) must not pin the slow form for the process: warn and re-probe on the next call.
        _KERNELS = None
        log_throttle(logger, "cell_moments.kernels", logging.WARNING, "fused cell-moment kernels failed to build (%s: %s); the scatter-add form is used for this call", type(exc).__name__, exc)
    return _KERNELS

def masked_cell_moments(cp: ModuleType, codes_g: Any, v_safe: Any, w: Any, n_cells: int) -> Optional[tuple]:
    """``(cnt, mean, cm2, cm3, cm4)`` per cell over the rows weighted by ``w`` (``codes_g`` int64 in ``[0, n_cells)``, ``v_safe`` finite double precision), or ``None`` when the
    fused kernels cannot be used (too many cells for shared memory, or no support) and the caller should take the scatter-add form."""
    nc = int(n_cells)
    if nc > MAX_CELLS or nc < 1:
        if nc > MAX_CELLS:
            log_throttle(logger, "cell_moments.masked_too_many_cells", logging.INFO, "cell moments: %d cells exceed the fused kernels' shared-memory limit of %d; the scatter-add form is used", nc, MAX_CELLS)
        return None
    kernels = _kernels(cp)
    if kernels is None:
        return None
    k1, k2 = kernels
    n = int(codes_g.shape[0])
    threads = block_size_for(k2, dyn_smem=3 * nc * 8, work_items=n)
    blocks = max(1, min((n + threads - 1) // threads, 4 * cp.cuda.Device().attributes["MultiProcessorCount"]))
    codes = codes_g if codes_g.dtype == cp.int64 else codes_g.astype(cp.int64)
    # The kernels declare ``double*`` for the samples, the weights and every output, so each is a float64 buffer (the per-cell sums are double-precision atomic accumulators).
    v_safe = v_safe if v_safe.dtype == cp.float64 else v_safe.astype(cp.float64)  # Intentional float64: kernel signature is double*
    w = w if w.dtype == cp.float64 else w.astype(cp.float64)  # Intentional float64: kernel signature is double*
    cnt = cp.zeros(nc, dtype=cp.float64)  # Intentional float64: double* atomic accumulator
    s1 = cp.zeros(nc, dtype=cp.float64)  # Intentional float64: double* atomic accumulator
    k1((blocks,), (threads,), (codes, v_safe, w, cp.int64(n), cp.int32(nc), cnt, s1), shared_mem=2 * nc * 8)
    mean = s1 / cp.maximum(cnt, 1.0)
    cm2 = cp.zeros(nc, dtype=cp.float64)  # Intentional float64: double* atomic accumulator
    cm3 = cp.zeros(nc, dtype=cp.float64)  # Intentional float64: double* atomic accumulator
    cm4 = cp.zeros(nc, dtype=cp.float64)  # Intentional float64: double* atomic accumulator
    k2((blocks,), (threads,), (codes, v_safe, w, mean, cp.int64(n), cp.int32(nc), cm2, cm3, cm4), shared_mem=3 * nc * 8)
    return cnt, mean, cm2, cm3, cm4

# --- all folds in two launches -------------------------------------------------------------------------------------------------------------------------------------------------
# A fold's train rows are every finite row outside the fold. ``masked_cell_moments`` is launched per fold (two launches, a weight vector and the output arrays each), and the per-fold
# tables then have to be stacked for the OOF gather. Here a thread handles a row for ALL folds at once: the row adds to the histogram of every fold except its own, into a shared
# ``(n_folds, n_cells)`` histogram that is merged into the global ``(n_folds, n_cells)`` tables once per block. Per-row terms are the expressions of the per-fold kernels (``w`` is 1.0 on a
# train row, and a test row would add an exact 0.0), so the tables hold the same moments; only the order of the atomic additions differs, as it already does between runs.
_FOLDS_PASS1_SRC = r"""
// dtype-ok: Intentional float64, reviewed 2026-11-05: per-cell moments are double atomic accumulators whose results are compared with thresholds; the host passes double explicitly. Float shared atomics would move the thresholded statistics at ~1e-5, for 0.3 s of a 90 s fit (3.2% of kernel time): revisit with a selection-parity A/B.
extern "C" __global__ void fold_cell_sums(const long long* codes, const double* v, const double* fin, const long long* fold, long long n, int nc, int nf, double* cnt_out, double* sum_out) {
    extern __shared__ double sh[];
    for (int i = threadIdx.x; i < 2 * nf * nc; i += blockDim.x) sh[i] = 0.0;
    __syncthreads();
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        int c = (int)codes[i];
        int fi = (int)fold[i];
        double wi = fin[i];
        double vi = v[i] * wi;
        for (int f = 0; f < nf; ++f) {
            if (f != fi) {
                atomicAdd(&sh[f * nc + c], wi);
                atomicAdd(&sh[nf * nc + f * nc + c], vi);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nf * nc; i += blockDim.x) {
        atomicAdd(&cnt_out[i], sh[i]);
        atomicAdd(&sum_out[i], sh[nf * nc + i]);
    }
}
"""

_FOLDS_PASS2_SRC = r"""
// dtype-ok: Intentional float64, reviewed 2026-11-05: per-cell moments are double atomic accumulators whose results are compared with thresholds; the host passes double explicitly. Float shared atomics would move the thresholded statistics at ~1e-5, for 0.3 s of a 90 s fit (3.2% of kernel time): revisit with a selection-parity A/B.
extern "C" __global__ void fold_cell_centred(const long long* codes, const double* v, const double* fin, const long long* fold, const double* mean, long long n, int nc, int nf,
                                              double* cm2_out, double* cm3_out, double* cm4_out) {
    extern __shared__ double sh[];
    for (int i = threadIdx.x; i < 3 * nf * nc; i += blockDim.x) sh[i] = 0.0;
    __syncthreads();
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        int c = (int)codes[i];
        int fi = (int)fold[i];
        double wi = fin[i];
        double vi = v[i];
        for (int f = 0; f < nf; ++f) {
            if (f != fi) {
                double d = vi - mean[f * nc + c];
                double d2 = d * d;
                atomicAdd(&sh[f * nc + c], d2 * wi);
                atomicAdd(&sh[nf * nc + f * nc + c], d2 * d * wi);
                atomicAdd(&sh[2 * nf * nc + f * nc + c], d2 * d2 * wi);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nf * nc; i += blockDim.x) {
        atomicAdd(&cm2_out[i], sh[i]);
        atomicAdd(&cm3_out[i], sh[nf * nc + i]);
        atomicAdd(&cm4_out[i], sh[2 * nf * nc + i]);
    }
}
"""

# The second pass with the means formed in the kernel: every block divides the sums by the counts of the first pass into a shared table (the division ``s1 / max(cnt, 1)`` the host
# chain made with two launches, the same IEEE operation, so the same bits) and reads its means from there; block 0 also writes them out for the caller. Needs ``4 * nf * nc`` shared doubles.
_FOLDS_PASS2_MEAN_SRC = r"""
// dtype-ok: Intentional float64, reviewed 2026-11-05: per-cell moments are double atomic accumulators whose results are compared with thresholds; the host passes double explicitly.
extern "C" __global__ void fold_cell_centred_mean(const long long* codes, const double* v, const double* fin, const long long* fold, const double* cnt, const double* s1, long long n, int nc, int nf,
                                                   double* mean_out, double* cm2_out, double* cm3_out, double* cm4_out) {
    extern __shared__ double sh[];
    const int t = nf * nc;
    double* mean = sh + 3 * t;
    for (int i = threadIdx.x; i < 3 * t; i += blockDim.x) sh[i] = 0.0;
    for (int i = threadIdx.x; i < t; i += blockDim.x) {
        const double m = s1[i] / fmax(cnt[i], 1.0);
        mean[i] = m;
        if (blockIdx.x == 0) mean_out[i] = m;
    }
    __syncthreads();
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        int c = (int)codes[i];
        int fi = (int)fold[i];
        double wi = fin[i];
        double vi = v[i];
        for (int f = 0; f < nf; ++f) {
            if (f != fi) {
                double d = vi - mean[f * nc + c];
                double d2 = d * d;
                atomicAdd(&sh[f * nc + c], d2 * wi);
                atomicAdd(&sh[t + f * nc + c], d2 * d * wi);
                atomicAdd(&sh[2 * t + f * nc + c], d2 * d2 * wi);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < t; i += blockDim.x) {
        atomicAdd(&cm2_out[i], sh[i]);
        atomicAdd(&cm3_out[i], sh[t + i]);
        atomicAdd(&cm4_out[i], sh[2 * t + i]);
    }
}
"""
# The first pass with no memset: the blocks add into ``acc`` (2 * nf * nc doubles, zero on entry: the zeroed workspace of the stream) as ``fold_cell_sums`` adds into its tables, and
# the last block to arrive (``arrivals``, zero on entry) copies the totals into ``cnt_out`` / ``sum_out`` and puts ``acc`` and the counter back to zero. Every block also zeroes the
# ``clr_n`` doubles of ``clr`` (the second pass's tables, which it adds into after this launch ends), so the caller zeroes nothing. Same per-row terms and atomics as ``fold_cell_sums``.
_FOLDS_PASS1_ONCE_SRC = r"""
// dtype-ok: Intentional float64, reviewed 2026-11-05: per-cell moments are double atomic accumulators whose results are compared with thresholds; the host passes double explicitly.
extern "C" __global__ void fold_cell_sums_once(const long long* codes, const double* v, const double* fin, const long long* fold, long long n, int nc, int nf, double* cnt_out, double* sum_out,
                                               double* acc, unsigned int* arrivals, double* clr, long long clr_n) {
    extern __shared__ double sh[];
    __shared__ int s_last;
    const int t = nf * nc;
    for (int i = threadIdx.x; i < 2 * t; i += blockDim.x) sh[i] = 0.0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < clr_n; i += (long long)gridDim.x * blockDim.x) clr[i] = 0.0;
    __syncthreads();
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        int c = (int)codes[i];
        int fi = (int)fold[i];
        double wi = fin[i];
        double vi = v[i] * wi;
        for (int f = 0; f < nf; ++f) {
            if (f != fi) {
                atomicAdd(&sh[f * nc + c], wi);
                atomicAdd(&sh[t + f * nc + c], vi);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < t; i += blockDim.x) {
        atomicAdd(&acc[i], sh[i]);
        atomicAdd(&acc[t + i], sh[t + i]);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = (atomicAdd(arrivals, 1u) == gridDim.x - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int i = threadIdx.x; i < t; i += blockDim.x) {
        cnt_out[i] = __ldcg(acc + i);
        sum_out[i] = __ldcg(acc + t + i);
        acc[i] = 0.0;
        acc[t + i] = 0.0;
    }
    if (threadIdx.x == 0) arrivals[0] = 0u;
}
"""
_FOLD_ONCE: dict = {}
_FOLD_ONCE_LOCK = threading.Lock()


def kernel_sums_once(cp: Any, real: Any = None) -> Any:
    """``fold_cell_sums_once`` compiled once (``real`` unused: the accumulators are double); registry factory."""
    with _FOLD_ONCE_LOCK:
        k = _FOLD_ONCE.get("k")
        if k is None:
            k = cp.RawKernel(_FOLDS_PASS1_ONCE_SRC, "fold_cell_sums_once")
            k.compile()
            _FOLD_ONCE["k"] = k
        return k


def _sums_once_on() -> bool:
    """Whether the first pass runs on the stream's zeroed accumulators with no memset (default) or adds into one zeroed buffer of the five tables (``MLFRAME_FOLD_SUMS_ONCE=0``).

    GTX 1050 Ti (65 C, 1733 MHz), 100000 rows, 600 interleaved calls: ``fold_cell_sums_once`` 233.7 us on the card against 232.1 us for ``fold_cell_sums`` plus a 0.75 us memset;
    host time 192 against 214 us at 5 folds x 12 cells, 162 against 154 us at 5 x 40 (one ``cupy.zeros`` call less, about 19 us of host)."""
    return os.environ.get("MLFRAME_FOLD_SUMS_ONCE", "1").strip().lower() not in ("0", "false", "off", "no")


_FOLD_MEAN_KERNEL: Any = None
_FOLD_KERNELS: Optional[tuple] = None
_FOLD_UNAVAILABLE = False
_SHARED_DOUBLES = 6144  # 48 KB of shared memory per block

def _fold_kernels(cp) -> Optional[tuple]:
    """Compile (once) the two all-folds kernels; ``None`` when the device cannot build them."""
    global _FOLD_KERNELS, _FOLD_UNAVAILABLE
    if _FOLD_KERNELS is not None or _FOLD_UNAVAILABLE:
        return _FOLD_KERNELS
    try:
        _FOLD_KERNELS = (cp.RawKernel(_FOLDS_PASS1_SRC, "fold_cell_sums"), cp.RawKernel(_FOLDS_PASS2_SRC, "fold_cell_centred"))
        _FOLD_KERNELS[0].compile()
        _FOLD_KERNELS[1].compile()
    except ImportError as exc:
        _FOLD_KERNELS = None
        _FOLD_UNAVAILABLE = True  # a missing toolkit stays missing for the process
        logger.warning("cell moments: the all-folds kernels are unavailable (%s: %s); the per-fold form is used for this process", type(exc).__name__, exc)
    except Exception as exc:
        # A transient failure must not pin the per-fold form for the process: warn and re-probe on the next call.
        _FOLD_KERNELS = None
        log_throttle(logger, "cell_moments.fold_kernels", logging.WARNING, "cell moments: the all-folds kernels failed to build (%s: %s), the per-fold form is used for this call", type(exc).__name__, exc)
    return _FOLD_KERNELS


def _fold_mean_kernel(cp) -> Any:
    """``fold_cell_centred_mean`` compiled once, or ``None`` when it does not build (the caller then forms the means on the host side and runs ``fold_cell_centred``)."""
    global _FOLD_MEAN_KERNEL
    if _FOLD_MEAN_KERNEL is None:
        try:
            k = cp.RawKernel(_FOLDS_PASS2_MEAN_SRC, "fold_cell_centred_mean")
            k.compile()
            _FOLD_MEAN_KERNEL = k
        except Exception as exc:
            log_throttle(logger, "cell_moments.fold_mean_kernel", logging.WARNING, "cell moments: the in-kernel means pass failed to build (%s: %s); the two-launch means are used", type(exc).__name__, exc)
            return None
    return _FOLD_MEAN_KERNEL


def fold_cell_moments(cp: ModuleType, codes_g: Any, v_safe: Any, finite_f: Any, fold_g: Any, n_folds: int, n_cells: int) -> Optional[tuple]:
    """``(cnt, mean, cm2, cm3, cm4)`` as ``(n_folds, n_cells)`` tables: row ``f`` holds the moments of the TRAIN rows of fold ``f`` (every finite row whose fold is not ``f``).

    Two moment launches for all folds instead of two per fold, and the tables come out stacked. ``None`` when the kernels cannot be used (``3 * n_folds * n_cells`` doubles must fit in
    shared memory) so the caller takes the per-fold form."""
    # bench-attempt-rejected (2026-11-01, GTX 1050 Ti, 6 SMs): a larger grid than 4 blocks per SM (24 blocks of 256 threads). 48 / 96 / 192 blocks measured 0.95-1.07 ms / 0.98 / 0.99 ms against 0.95 ms for the
    #   pair of kernels at (5 folds, 12 cells), 0.67 / 0.79 / 0.69 / 0.70 at (5, 40) and 1.35 / 1.52 / 1.40 / 1.40 at (10, 30), values equal to 1e-10. The two kernels are bound by the shared-memory double atomics
    #   of the (folds x cells) tables, not by occupancy: more blocks add contention and no throughput. Keep 4 x SM count.
    nf, nc = int(n_folds), int(n_cells)
    if nf < 1 or nc < 1 or 3 * nf * nc > _SHARED_DOUBLES:
        if nf >= 1 and nc >= 1:
            log_throttle(
                logger, "cell_moments.fold_too_many_cells", logging.INFO,
                "cell moments: %d folds x %d cells need %d shared doubles, over the limit of %d; the per-fold form is used", nf, nc, 3 * nf * nc, _SHARED_DOUBLES,
            )
        return None
    kernels = _fold_kernels(cp)
    if kernels is None:
        return None
    k1, k2 = kernels
    n = int(codes_g.shape[0])
    threads = block_size_for(k2, dyn_smem=3 * nf * nc * 8, work_items=n)
    blocks = max(1, min((n + threads - 1) // threads, 4 * cp.cuda.Device().attributes["MultiProcessorCount"]))
    codes = codes_g if codes_g.dtype == cp.int64 else codes_g.astype(cp.int64)
    folds = fold_g if fold_g.dtype == cp.int64 else fold_g.astype(cp.int64)
    v_safe = v_safe if v_safe.dtype == cp.float64 else v_safe.astype(cp.float64)  # Intentional float64: kernel signature is double*
    finite_f = finite_f if finite_f.dtype == cp.float64 else finite_f.astype(cp.float64)  # Intentional float64: kernel signature is double*
    once = _sums_once_on()
    if once:
        from ._zeroed_workspace import zeroed_workspace

        tables = cp.empty((5, nf, nc), dtype=cp.float64)  # Intentional float64: double* atomic accumulators; the first pass writes the sums and zeroes the other three
    else:
        # one zeroed buffer for the five tables (one memset instead of five); each table is a contiguous row of it
        tables = cp.zeros((5, nf, nc), dtype=cp.float64)  # Intentional float64: double* atomic accumulators
    cnt, s1, cm2, cm3, cm4 = tables[0], tables[1], tables[2], tables[3], tables[4]
    if once:
        kernel_sums_once(cp)(
            (blocks,), (threads,),
            (codes, v_safe, finite_f, folds, cp.int64(n), cp.int32(nc), cp.int32(nf), cnt, s1,
             zeroed_workspace(cp, "fold_cell_sums_acc", 2 * nf * nc, np.float64), zeroed_workspace(cp, "fold_cell_sums_arrivals", 1, np.uint32), tables[2:], cp.int64(3 * nf * nc)),  # Intentional float64: double accumulators
            shared_mem=2 * nf * nc * 8,
        )
    else:
        k1((blocks,), (threads,), (codes, v_safe, finite_f, folds, cp.int64(n), cp.int32(nc), cp.int32(nf), cnt, s1), shared_mem=2 * nf * nc * 8)
    k2m = _fold_mean_kernel(cp) if 4 * nf * nc <= _SHARED_DOUBLES else None
    if k2m is not None:
        mean = cp.empty((nf, nc), dtype=cp.float64)  # Intentional float64: the means of the double sums
        k2m((blocks,), (threads,), (codes, v_safe, finite_f, folds, cnt, s1, cp.int64(n), cp.int32(nc), cp.int32(nf), mean, cm2, cm3, cm4), shared_mem=4 * nf * nc * 8)
        return cnt, mean, cm2, cm3, cm4
    mean = s1 / cp.maximum(cnt, 1.0)
    k2((blocks,), (threads,), (codes, v_safe, finite_f, folds, mean, cp.int64(n), cp.int32(nc), cp.int32(nf), cm2, cm3, cm4), shared_mem=3 * nf * nc * 8)
    return cnt, mean, cm2, cm3, cm4


# bench-rejected as the default (2026-11-21, GTX 1050 Ti): 0.5-2.3 ms more per call than the atomic kernels at 100000 rows, and the 100000 x 1000 fit still selected different sets run to run ([2, 4], [2], [2, 4]):
# it was not the (only) source of the run-to-run variation. Kept as ``*_deterministic``.
# --- deterministic form --------------------------------------------------------------------------------------------------------------------------------------------------------
# The atomic kernels above add in thread-scheduling order, so two calls on the same device data differ in the last bits (about 1e-13 absolute on 100000 rows), and a near-tie of the greedy
# that sits on such a table can flip from one fit to the next. Here one thread owns one (fold, cell) table cell of one row segment and adds the rows of its segment in ascending order;
# the per-segment partial tables are then summed over the segments by ``cupy.sum`` (a fixed-order reduction). The per-row terms are the expressions of the atomic kernels, so the tables
# are the same moments up to the order of the additions, and every call returns the same bits.
_DET_PASS1_SRC = r"""
extern "C" __global__ void det_cell_sums(const long long* codes, const double* v, const double* w, const long long* fold, int has_fold, long long n, long long seg_len, int nc, int nf,  // dtype-ok: deterministic form (opt-in, not the default): the caller allocates every buffer double and the per-segment partial sums must add in one fixed order at double precision
                                          double* part_cnt, double* part_sum) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int ncell = nf * nc;
    if (j >= ncell) return;
    int c = j % nc;
    int f = j / nc;
    long long s = blockIdx.y;
    long long lo = s * seg_len;
    long long hi = lo + seg_len;
    if (hi > n) hi = n;
    double cnt = 0.0, sum = 0.0;
    for (long long i = lo; i < hi; ++i) {
        if ((int)codes[i] != c) continue;
        if (has_fold && (int)fold[i] == f) continue;
        double wi = w[i];
        cnt += wi;
        sum += v[i] * wi;
    }
    part_cnt[s * ncell + j] = cnt;
    part_sum[s * ncell + j] = sum;
}
"""

_DET_PASS2_SRC = r"""
extern "C" __global__ void det_cell_centred(const long long* codes, const double* v, const double* w, const long long* fold, int has_fold, const double* mean, long long n, long long seg_len,  // dtype-ok: deterministic form (opt-in, not the default): the caller allocates every buffer double and the per-segment partial sums must add in one fixed order at double precision
                                             int nc, int nf, double* part2, double* part3, double* part4) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int ncell = nf * nc;
    if (j >= ncell) return;
    int c = j % nc;
    int f = j / nc;
    long long s = blockIdx.y;
    long long lo = s * seg_len;
    long long hi = lo + seg_len;
    if (hi > n) hi = n;
    double m = mean[j];
    double a2 = 0.0, a3 = 0.0, a4 = 0.0;
    for (long long i = lo; i < hi; ++i) {
        if ((int)codes[i] != c) continue;
        if (has_fold && (int)fold[i] == f) continue;
        double wi = w[i];
        double d = v[i] - m;
        double d2 = d * d;
        a2 += d2 * wi;
        a3 += d2 * d * wi;
        a4 += d2 * d2 * wi;
    }
    part2[s * ncell + j] = a2;
    part3[s * ncell + j] = a3;
    part4[s * ncell + j] = a4;
}
"""

_DET_KERNELS: Optional[tuple] = None
_DET_UNAVAILABLE = False
_DET_TARGET_THREADS = 32768
_DET_MAX_SEGMENTS = 512


def _det_kernels(cp) -> Optional[tuple]:
    """Compile (once) the deterministic kernels; ``None`` when the device cannot build them."""
    global _DET_KERNELS, _DET_UNAVAILABLE
    if _DET_KERNELS is not None or _DET_UNAVAILABLE:
        return _DET_KERNELS
    try:
        k = (cp.RawKernel(_DET_PASS1_SRC, "det_cell_sums"), cp.RawKernel(_DET_PASS2_SRC, "det_cell_centred"))
        k[0].compile()
        k[1].compile()
        _DET_KERNELS = k
    except ImportError as exc:
        _DET_UNAVAILABLE = True  # a missing toolkit stays missing for the process
        logger.warning("deterministic cell-moment kernels unavailable (%s: %s); the atomic form is used for this process", type(exc).__name__, exc)
    except Exception as exc:
        log_throttle(logger, "cell_moments.det_kernels", logging.WARNING, "deterministic cell-moment kernels failed to build (%s: %s); the atomic form is used for this call", type(exc).__name__, exc)
    return _DET_KERNELS


def _det_moments(cp: ModuleType, codes_g: Any, v: Any, w: Any, fold_g: Any, nf: int, nc: int) -> Optional[tuple]:
    """``(cnt, mean, cm2, cm3, cm4)`` tables of shape ``(nf * nc,)`` (``nf`` == 1 without folds) by the deterministic kernels, or ``None`` when they cannot be built."""
    kernels = _det_kernels(cp)
    if kernels is None:
        return None
    k1, k2 = kernels
    n = int(codes_g.shape[0])
    ncell = nf * nc
    codes = codes_g if codes_g.dtype == cp.int64 else codes_g.astype(cp.int64)
    v = v if v.dtype == cp.float64 else v.astype(cp.float64)  # Intentional float64: kernel signature is double*
    w = w if w.dtype == cp.float64 else w.astype(cp.float64)  # Intentional float64: kernel signature is double*
    has_fold = fold_g is not None
    folds = (fold_g if fold_g.dtype == cp.int64 else fold_g.astype(cp.int64)) if has_fold else codes
    segs = int(max(1, min(_DET_MAX_SEGMENTS, _DET_TARGET_THREADS // max(1, ncell), n)))
    seg_len = (n + segs - 1) // segs
    segs = (n + seg_len - 1) // seg_len if n > 0 else 1
    threads = min(256, max(32, ncell))
    grid = ((ncell + threads - 1) // threads, segs)
    pc = cp.empty((segs, ncell), dtype=cp.float64)  # Intentional float64: per-segment partial sums
    ps = cp.empty((segs, ncell), dtype=cp.float64)  # Intentional float64: per-segment partial sums
    k1(grid, (threads,), (codes, v, w, folds, cp.int32(1 if has_fold else 0), cp.int64(n), cp.int64(seg_len), cp.int32(nc), cp.int32(nf), pc, ps))
    cnt = pc.sum(axis=0)
    mean = ps.sum(axis=0) / cp.maximum(cnt, 1.0)
    p2 = cp.empty((segs, ncell), dtype=cp.float64)  # Intentional float64: per-segment partial sums
    p3 = cp.empty((segs, ncell), dtype=cp.float64)  # Intentional float64: per-segment partial sums
    p4 = cp.empty((segs, ncell), dtype=cp.float64)  # Intentional float64: per-segment partial sums
    k2(grid, (threads,), (codes, v, w, folds, cp.int32(1 if has_fold else 0), mean, cp.int64(n), cp.int64(seg_len), cp.int32(nc), cp.int32(nf), p2, p3, p4))
    return cnt, mean, p2.sum(axis=0), p3.sum(axis=0), p4.sum(axis=0)


def masked_cell_moments_deterministic(cp: ModuleType, codes_g: Any, v_safe: Any, w: Any, n_cells: int) -> Optional[tuple]:
    """:func:`masked_cell_moments` (atomic) with a fixed order of additions: the same ``(cnt, mean, cm2, cm3, cm4)`` per cell up to rounding, and the same bits on every call. ``None`` as the atomic form for
    too many cells."""
    nc = int(n_cells)
    if nc > MAX_CELLS or nc < 1:
        return masked_cell_moments(cp, codes_g, v_safe, w, n_cells)
    out = _det_moments(cp, codes_g, v_safe, w, None, 1, nc)
    return out if out is not None else masked_cell_moments(cp, codes_g, v_safe, w, n_cells)


def fold_cell_moments_deterministic(cp: ModuleType, codes_g: Any, v_safe: Any, finite_f: Any, fold_g: Any, n_folds: int, n_cells: int) -> Optional[tuple]:
    """:func:`fold_cell_moments` (atomic) with a fixed order of additions: ``(n_folds, n_cells)`` tables, the same bits on every call."""
    nf, nc = int(n_folds), int(n_cells)
    if nf < 1 or nc < 1 or 3 * nf * nc > _SHARED_DOUBLES:
        return fold_cell_moments(cp, codes_g, v_safe, finite_f, fold_g, n_folds, n_cells)
    out = _det_moments(cp, codes_g, v_safe, finite_f, fold_g, nf, nc)
    if out is None:
        return fold_cell_moments(cp, codes_g, v_safe, finite_f, fold_g, n_folds, n_cells)
    return tuple(t.reshape(nf, nc) for t in out)
