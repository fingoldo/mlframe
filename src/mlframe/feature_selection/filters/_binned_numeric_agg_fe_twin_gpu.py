"""GPU twin of ``_binned_numeric_agg_fe.centered_moments``: two-pass mean and centred sums of squares, cubes and fourth powers over one column, one fused block.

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

extern "C" __global__ void centered_moments(const {REAL}* v, const long long n, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    {ACC} s = 0.0;
    for (long long i = tid; i < n; i += bd) s += ({ACC})v[i];
    s = blk_sum(s, red);
    const {ACC} mean = s / ({ACC})n;
    {ACC} s2 = 0.0, s3 = 0.0, s4 = 0.0;
    for (long long i = tid; i < n; i += bd) {
        const {ACC} d = ({ACC})v[i] - mean;
        const {ACC} d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
    }
    s2 = blk_sum(s2, red);
    s3 = blk_sum(s3, red);
    s4 = blk_sum(s4, red);
    if (tid == 0) { out[0] = mean; out[1] = s2; out[2] = s3; out[3] = s4; }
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


def centered_moments_dev(vf):
    """Device form of ``centered_moments``: return ``(mean, m2, m3, m4)`` of the 1-D column ``vf`` as floats, or None for empty input or without CUDA."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    v = np.ascontiguousarray(vf, dtype=np.float64)
    n = int(v.shape[0])
    if n == 0:
        return None
    dv = cp.asarray(v)
    out = cp.zeros(4, dtype=cp.float64)
    kernel = _kernel(cp, "centered_moments")
    threads = threads_for(kernel, n)
    kernel((1,), (threads,), (dv, cp.int64(n), out), shared_mem=threads * 8)
    o = out.get()
    return float(o[0]), float(o[1]), float(o[2]), float(o[3])


__all__ = ["centered_moments_dev"]
