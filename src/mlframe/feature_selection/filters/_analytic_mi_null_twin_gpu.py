"""GPU twin of ``_analytic_mi_null.occupied_bins_per_col``: number of distinct non-negative bin codes per column; one block per column marks a presence array and counts it.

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

extern "C" __global__ void occupied_bins(const long long* codes, const long long n, const int K, const int M,
                                        unsigned char* flags, long long* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int k = blockIdx.x;
    unsigned char* f = flags + (long long)k * M;
    for (long long i = tid; i < n; i += bd) {
        const long long v = codes[i * K + k];
        if (v >= 0 && v < M) f[v] = 1;
    }
    __syncthreads();
    {ACC} cnt = 0.0;
    for (int m = tid; m < M; m += bd) cnt += f[m] ? 1.0 : 0.0;
    cnt = blk_sum(cnt, red);
    if (tid == 0) out[k] = (long long)cnt;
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
    """Return True when the given cupy module reports at least one CUDA device; False on any error."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def occupied_bins_per_col_dev(disc_2d, nt=0):
    """Device form of ``occupied_bins_per_col``: count the distinct non-negative bin codes in each column of the int64 matrix ``disc_2d``.

    Returns an int64 host array of length K, or None when cupy or a CUDA device is unavailable. The argument ``nt`` is accepted but unused here.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    c = np.ascontiguousarray(disc_2d, dtype=np.int64)
    n, K = int(c.shape[0]), int(c.shape[1])
    out = cp.zeros(K, dtype=cp.int64)
    if n == 0 or K == 0:
        return out.get()
    dc = cp.asarray(c)
    M = int(max(int(c.max()), 0)) + 1
    flags = cp.zeros(K * M, dtype=cp.uint8)
    kernel = _kernel(cp, "occupied_bins")
    threads = threads_for(kernel, n)
    kernel((K,), (threads,), (dc, cp.int64(n), cp.int32(K), cp.int32(M), flags, out), shared_mem=threads * 8)
    return out.get()


__all__ = ["occupied_bins_per_col_dev"]
