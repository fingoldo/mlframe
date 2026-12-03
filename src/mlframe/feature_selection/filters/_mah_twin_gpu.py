"""GPU twin of ``_mah._mi_from_joint``: plug-in MI of a joint count matrix; marginals by integer atomics, one fused block.

Type-generic source: ``{REAL}`` is the frequency type and ``{ACC}`` the accumulator; the host statistic is compared at double precision.
Block size comes from ``threads_for``; reductions are block-level with dynamic shared memory.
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

extern "C" __global__ void mi_from_joint(const long long* joint, const int Kx, const int Ky, const long long n,
                                        long long* px, long long* py, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    for (int i = tid; i < Kx; i += bd) px[i] = 0;
    for (int j = tid; j < Ky; j += bd) py[j] = 0;
    __syncthreads();
    const int KK = Kx * Ky;
    for (int idx = tid; idx < KK; idx += bd) {
        const long long v = joint[idx];
        if (v > 0) {
            atomicAdd((unsigned long long*)&px[idx / Ky], (unsigned long long)v);
            atomicAdd((unsigned long long*)&py[idx % Ky], (unsigned long long)v);
        }
    }
    __syncthreads();
    const {ACC} n_f = ({ACC})n;
    {ACC} mi = 0.0;
    for (int idx = tid; idx < KK; idx += bd) {
        const long long nab = joint[idx];
        if (nab == 0) continue;
        const long long a = px[idx / Ky];
        const long long b = py[idx % Ky];
        if (a == 0 || b == 0) continue;
        mi += (({ACC})nab / n_f) * log((({ACC})nab * n_f) / (({ACC})a * ({ACC})b));
    }
    const {ACC} tot = blk_sum(mi, red);
    if (tid == 0) out[0] = tot;
}

"""

_MODULES: dict = {}


def _kernel(cp: Any, name: str) -> Any:
    """Compile the kernel source with double types once per kernel name and return the cached CUDA function."""
    if name not in _MODULES:
        code = _SRC.replace("{ACC}", "double").replace("{REAL}", "double")
        _MODULES[name] = cp.RawModule(code=code, options=("--std=c++14",)).get_function(name)
    return _MODULES[name]


def _cuda(cp: Any) -> bool:
    """Return True when cupy reports at least one CUDA device, False when the query fails or finds none."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def mi_from_joint_dev(joint, n=None):
    """Device twin of the plug-in MI of a 2-D joint count table ``joint``, with ``n`` defaulting to its sum. Returns a Python float, 0.0 for an empty table, or
    None without CUDA.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    j = np.ascontiguousarray(joint, dtype=np.int64)
    Kx, Ky = int(j.shape[0]), int(j.shape[1])
    N = int(j.sum()) if n is None else int(n)
    if N <= 0 or Kx == 0 or Ky == 0:
        return 0.0
    dj = cp.asarray(j.ravel())
    px = cp.zeros(Kx, dtype=cp.int64)
    py = cp.zeros(Ky, dtype=cp.int64)
    out = cp.zeros(1, dtype=cp.float64)
    kernel = _kernel(cp, "mi_from_joint")
    threads = threads_for(kernel, Kx * Ky)
    kernel((1,), (threads,), (dj, cp.int32(Kx), cp.int32(Ky), cp.int64(N), px, py, out), shared_mem=threads * 8)
    return float(out.get()[0])
