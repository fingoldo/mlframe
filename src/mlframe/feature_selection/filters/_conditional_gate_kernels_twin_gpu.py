"""GPU twin of ``_conditional_gate_kernels.gate_mask``: fused (n, n_tau) block feats[i, j] = av[i] if cv[i] > taus[j] else av[i] * 0, one thread per output cell.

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

extern "C" __global__ void gate_mask(const {REAL}* cv, const {REAL}* av, const {REAL}* taus, const long long n, const int k, {REAL}* out)
{
    const long long total = n * (long long)k;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (long long)gridDim.x * blockDim.x) {
        const long long i = idx / k;
        const int j = (int)(idx % k);
        const {REAL} a = av[i];
        const {REAL} off = a * ({REAL})0;
        out[idx] = cv[i] > taus[j] ? a : off;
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


def gate_mask_dev(cv, av, taus):
    """Build the (n, n_tau) gate block on the device: ``out[i, j]`` is ``av[i]`` where ``cv[i] > taus[j]``, else 0.

    Returns a host ndarray, or None when CuPy or a CUDA device is unavailable.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    c = cp.asarray(np.ascontiguousarray(cv, dtype=np.float64))
    a = cp.asarray(np.ascontiguousarray(av, dtype=np.float64))
    t = cp.asarray(np.ascontiguousarray(taus, dtype=np.float64))
    n, k = int(a.shape[0]), int(t.shape[0])
    out = cp.empty((n, k), dtype=cp.float64)
    if n == 0 or k == 0:
        return out.get()
    kernel = _kernel(cp, "gate_mask")
    threads = threads_for(kernel, n * k)
    kernel(((n * k + threads - 1) // threads,), (threads,), (c, a, t, cp.int64(n), cp.int32(k), out))
    return out.get()


__all__ = ["gate_mask_dev"]
