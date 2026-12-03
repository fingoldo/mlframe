"""GPU twin of ``_composite_group_agg_fe.composite_residuals``: per-row z-score by group and ratio to the group denominator, non-finite results replaced as the host does.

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

extern "C" __global__ void composite_residuals(const {REAL}* x, const long long* inverse, const {REAL}* mean_u, const {REAL}* std_u,
                                              const {REAL}* denom_u, const long long n, {REAL}* z_out, {REAL}* r_out)
{
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const long long g = inverse[i];
        const {REAL} xi = x[i];
        const {REAL} z = (xi - mean_u[g]) / std_u[g];
        z_out[i] = isfinite(z) ? z : ({REAL})0;
        const {REAL} q = xi / denom_u[g];
        r_out[i] = isfinite(q) ? q : ({REAL})1;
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
    """Return True when cupy reports at least one CUDA device, False on any error."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def composite_residuals_dev(x, inverse, mean_u, std_u, denom_u):
    """Device twin of ``composite_residuals``: per-row group z-score and ratio to the group denominator, as two host arrays (z, r), or None without CUDA."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    xd = cp.asarray(np.ascontiguousarray(x, dtype=np.float64))
    n = int(xd.shape[0])
    inv = cp.asarray(np.ascontiguousarray(inverse, dtype=np.int64))
    mu = cp.asarray(np.ascontiguousarray(mean_u, dtype=np.float64))
    sd = cp.asarray(np.ascontiguousarray(std_u, dtype=np.float64))
    dn = cp.asarray(np.ascontiguousarray(denom_u, dtype=np.float64))
    z = cp.empty(n, dtype=cp.float64)
    r = cp.empty(n, dtype=cp.float64)
    if n == 0:
        return z.get(), r.get()
    kernel = _kernel(cp, "composite_residuals")
    threads = threads_for(kernel, n)
    kernel(((n + threads - 1) // threads,), (threads,), (xd, inv, mu, sd, dn, cp.int64(n), z, r))
    return z.get(), r.get()


__all__ = ["composite_residuals_dev"]
