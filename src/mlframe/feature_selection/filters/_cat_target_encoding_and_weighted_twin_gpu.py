"""GPU twin of ``_cat_target_encoding_and_weighted.cell_sum_cnt``: per-cell running sum of y and row count over the rows, by integer atomics on double.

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

extern "C" __global__ void cell_sum_cnt(const long long* classes, const {REAL}* y, const long long n, {ACC}* cell_sum, {ACC}* cell_cnt)
{
    for (long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += (long long)gridDim.x * blockDim.x) {
        const long long c = classes[r];
        atomicAdd(&cell_sum[c], ({ACC})y[r]);
        atomicAdd(&cell_cnt[c], ({ACC})1);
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
    """True when CuPy reports at least one CUDA device; False if the query raises."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def cell_sum_cnt_dev(classes, y, n_uniq):
    """Per-cell sum of ``y`` and row count over the integer cell codes ``classes``, as two host float64 arrays of length ``n_uniq``.

    The sums and counts are accumulated on the device with atomic adds. Returns ``None`` without CUDA.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    cl = cp.asarray(np.ascontiguousarray(classes, dtype=np.int64))
    yd = cp.asarray(np.ascontiguousarray(y, dtype=np.float64))
    n = int(cl.shape[0])
    s = cp.zeros(int(n_uniq), dtype=cp.float64)
    c = cp.zeros(int(n_uniq), dtype=cp.float64)
    if n == 0:
        return s.get(), c.get()
    kernel = _kernel(cp, "cell_sum_cnt")
    threads = threads_for(kernel, n)
    kernel(((n + threads - 1) // threads,), (threads,), (cl, yd, cp.int64(n), s, c))
    return s.get(), c.get()


__all__ = ["cell_sum_cnt_dev"]
