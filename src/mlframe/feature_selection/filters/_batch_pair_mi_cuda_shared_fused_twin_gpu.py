"""GPU twin of ``_batch_pair_mi_cuda_shared_fused.col_min_max``: per-column minimum and maximum of an integer code matrix; one block per column strides the rows.

Type-generic source: ``{REAL}`` is the value type and ``{ACC}`` the accumulator; both are double here because the host statistic is compared at
double precision. Block size comes from ``threads_for``. The code matrix goes up in column blocks of at most ``_BLOCK_BYTES`` (the columns are independent), so device memory
does not grow with the column count.

Criterion dtype: none, the kernel is integer-only (no float operand, so no ``crit_float_dtype`` choice applies).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._device_blocks import item_blocks
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_BLOCK_BYTES = 256 << 20  # device bytes of one column block of the code matrix

# literal-set-ok: numbers quoted in this kernel's source: its own measurement note, or a hash constant that must equal the host's
_SRC = r"""
__device__ {ACC} blk_sum({ACC} v, {ACC}* red)
{
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    red[tid] = v;
    __syncthreads();
    int p = 1;
    while (p * 2 <= bd) p *= 2;
    if (tid + p < bd) red[tid] += red[tid + p];
    __syncthreads();
    for (int st = p / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const {ACC} r = red[0];
    __syncthreads();
    return r;
}

// coalescing-ok: one block per column reading the row-major matrix; timed against a transposed copy (n = 1000000, K = 8: 1.46 ms strided against 4.84 ms with the copy; K = 64: 27.2 against 38.9 ms)
extern "C" __global__ void col_min_max(const long long* f, const long long n, const int K, long long* lo, long long* hi)
{
    extern __shared__ long long smm[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int k = blockIdx.x;
    long long* smin = smm;
    long long* smax = smm + bd;
    long long mn = 9223372036854775807LL;
    long long mx = -9223372036854775807LL - 1LL;
    for (long long i = tid; i < n; i += bd) {
        const long long v = f[i * (long long)K + k];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    smin[tid] = mn;
    smax[tid] = mx;
    __syncthreads();
    int p = 1;
    while (p * 2 <= bd) p *= 2;
    if (tid + p < bd) {
        if (smin[tid + p] < smin[tid]) smin[tid] = smin[tid + p];
        if (smax[tid + p] > smax[tid]) smax[tid] = smax[tid + p];
    }
    __syncthreads();
    for (int st = p / 2; st > 0; st >>= 1) {
        if (tid < st) {
            if (smin[tid + st] < smin[tid]) smin[tid] = smin[tid + st];
            if (smax[tid + st] > smax[tid]) smax[tid] = smax[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        lo[k] = smin[0];
        hi[k] = smax[0];
    }
}

"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, name: str) -> Any:
    """The fused kernel compiled once; ``{REAL}`` and ``{ACC}`` are double on every device."""
    with _CACHE_LOCK:
        if name not in _MODULES:
            code = _SRC.replace("{ACC}", "double").replace("{REAL}", "double")
            _MODULES[name] = cp.RawModule(code=code, options=("--std=c++14",)).get_function(name)
        return _MODULES[name]


def _cuda(cp: Any) -> bool:
    """Return True when CuPy reports at least one CUDA device; any error while querying the runtime counts as no device."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
        return False


def col_min_max_dev(factors_data):
    """Return the per-column minimum and maximum of the int64 code matrix ``factors_data`` as two host arrays ``(lo, hi)``.

    Returns None when CuPy or a CUDA device is unavailable.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    n, K = int(factors_data.shape[0]), int(factors_data.shape[1])
    lo = np.zeros(K, dtype=np.int64)
    hi = np.zeros(K, dtype=np.int64)
    if n == 0 or K == 0:
        return lo, hi
    kernel = _kernel(cp, "col_min_max")
    threads = threads_for(kernel, n)
    # column blocks: the device holds at most _BLOCK_BYTES of the int64 matrix at once, so the footprint does not grow with the number of columns
    for c0, c1 in item_blocks(cp, K, 8 * n, _BLOCK_BYTES):
        f = cp.ascontiguousarray(cp.asarray(factors_data[:, c0:c1], dtype=cp.int64))
        lo_b = cp.zeros(c1 - c0, dtype=cp.int64)
        hi_b = cp.zeros(c1 - c0, dtype=cp.int64)
        kernel((c1 - c0,), (threads,), (f.ravel(), cp.int64(n), cp.int32(c1 - c0), lo_b, hi_b), shared_mem=threads * 16)
        lo[c0:c1] = lo_b.get()
        hi[c0:c1] = hi_b.get()
    return lo, hi


__all__ = ["col_min_max_dev"]
