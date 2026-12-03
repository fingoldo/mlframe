"""GPU twin of ``_batch_pair_mi_cuda_shared_fused.col_min_max``: per-column minimum and maximum of an integer code matrix; one block per column strides the rows.

Type-generic source: ``{REAL}`` is the value type and ``{ACC}`` the accumulator; both are double here because the host statistic is compared at
double precision. Block size comes from ``threads_for``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for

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


def _kernel(cp: Any, name: str) -> Any:
    """The fused kernel compiled once; ``{REAL}`` and ``{ACC}`` are double on every device."""
    if name not in _MODULES:
        code = _SRC.replace("{ACC}", "double").replace("{REAL}", "double")
        _MODULES[name] = cp.RawModule(code=code, options=("--std=c++14",)).get_function(name)
    return _MODULES[name]


def _cuda(cp: Any) -> bool:
    """Return True when CuPy reports at least one CUDA device; any error while querying the runtime counts as no device."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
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
    f = np.ascontiguousarray(factors_data, dtype=np.int64)
    n, K = int(f.shape[0]), int(f.shape[1])
    lo = cp.zeros(K, dtype=cp.int64)
    hi = cp.zeros(K, dtype=cp.int64)
    if n == 0 or K == 0:
        return lo.get(), hi.get()
    kernel = _kernel(cp, "col_min_max")
    threads = threads_for(kernel, n)
    kernel((K,), (threads,), (cp.asarray(f.ravel()), cp.int64(n), cp.int32(K), lo, hi), shared_mem=threads * 16)
    return lo.get(), hi.get()


__all__ = ["col_min_max_dev"]
