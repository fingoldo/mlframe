"""GPU twin of ``_cmi_strata_tables_njit.stratum_margins``: per-stratum x-level and y-level counts, integer atomics over the rows.

Type-generic source: ``{REAL}`` is the value type and ``{ACC}`` the accumulator; both are double here because the host statistic is compared at
double precision. Block size comes from ``threads_for``.
"""

from __future__ import annotations

from typing import Any

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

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

extern "C" __global__ void stratum_margins(const long long* x, const long long* y, const long long* s, const long long n,
                                          const int nX, const int nY, long long* row_m, long long* col_m)
{
    for (long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += (long long)gridDim.x * blockDim.x) {
        const long long sv = s[r];
        atomicAdd((unsigned long long*)&row_m[sv * nX + x[r]], 1ULL);
        atomicAdd((unsigned long long*)&col_m[sv * nY + y[r]], 1ULL);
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
    """Return True when cupy reports at least one CUDA device, False when the query fails or finds none."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
        return False


def stratum_margins_dev(x_codes, y_codes, s_codes, n_s, n_x, n_y):
    """Device twin of the per-stratum contingency margins. Counts (stratum, x) and (stratum, y) pairs on the GPU and returns host int64 arrays
    of shape (n_s, n_x)
    and (n_s, n_y), or None without CUDA.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    xd = cp.ascontiguousarray(cp.asarray(x_codes, dtype=cp.int64))
    yd = cp.ascontiguousarray(cp.asarray(y_codes, dtype=cp.int64))
    sd = cp.ascontiguousarray(cp.asarray(s_codes, dtype=cp.int64))
    row_m = cp.zeros((int(n_s), int(n_x)), dtype=cp.int64)
    col_m = cp.zeros((int(n_s), int(n_y)), dtype=cp.int64)
    n = int(xd.shape[0])
    if n == 0:
        return row_m.get(), col_m.get()
    kernel = _kernel(cp, "stratum_margins")
    threads = threads_for(kernel, n)
    kernel(((n + threads - 1) // threads,), (threads,), (xd, yd, sd, cp.int64(n), cp.int32(int(n_x)), cp.int32(int(n_y)), row_m, col_m))
    return row_m.get(), col_m.get()


__all__ = ["stratum_margins_dev"]
