"""GPU twin of ``_mah._mi_from_joint``: plug-in MI of a joint count matrix; marginals by integer atomics, one fused block.

Type-generic source: ``{REAL}`` is the frequency type and ``{ACC}`` the accumulator; the host statistic is compared at double precision.
Block size comes from ``threads_for``; reductions are block-level with dynamic shared memory.
"""

from __future__ import annotations

from typing import Any

import numpy as np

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

extern "C" __global__ void mi_from_joint_batch(const long long* joint, const int Kx, const int Ky, const long long* ns,
                                               long long* px, long long* py, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const long long* jt = joint + (size_t)t * Kx * Ky;
    long long* pxt = px + (size_t)t * Kx;
    long long* pyt = py + (size_t)t * Ky;
    for (int i = tid; i < Kx; i += bd) pxt[i] = 0;
    for (int j = tid; j < Ky; j += bd) pyt[j] = 0;
    __syncthreads();
    const int KK = Kx * Ky;
    for (int idx = tid; idx < KK; idx += bd) {
        const long long v = jt[idx];
        if (v > 0) {
            atomicAdd((unsigned long long*)&pxt[idx / Ky], (unsigned long long)v);
            atomicAdd((unsigned long long*)&pyt[idx % Ky], (unsigned long long)v);
        }
    }
    __syncthreads();
    const {ACC} n_f = ({ACC})ns[t];
    {ACC} mi = 0.0;
    for (int idx = tid; idx < KK; idx += bd) {
        const long long nab = jt[idx];
        if (nab == 0) continue;
        const long long a = pxt[idx / Ky];
        const long long b = pyt[idx % Ky];
        if (a == 0 || b == 0) continue;
        mi += (({ACC})nab / n_f) * log((({ACC})nab * n_f) / (({ACC})a * ({ACC})b));
    }
    const {ACC} tot = blk_sum(mi, red);
    if (tid == 0) out[t] = tot;
}

"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, name: str) -> Any:
    """Compile the kernel source with double types once per kernel name and return the cached CUDA function."""
    with _CACHE_LOCK:
        if name not in _MODULES:
            code = _SRC.replace("{ACC}", "double").replace("{REAL}", "double")
            _MODULES[name] = cp.RawModule(code=code, options=("--std=c++14",)).get_function(name)
        return _MODULES[name]


_SCRATCH: dict = {}


def _scratch(cp: Any, Kx: int, Ky: int) -> tuple:
    """Marginal and output buffers for a ``(Kx, Ky)`` table, allocated once per shape: the kernel zeroes the marginals itself."""
    with _CACHE_LOCK:
        key = (Kx, Ky)
        if key not in _SCRATCH:
            _SCRATCH[key] = (cp.zeros(Kx, dtype=cp.int64), cp.zeros(Ky, dtype=cp.int64), cp.zeros(1, dtype=cp.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
        return _SCRATCH[key]  # type: ignore[no-any-return]


def mi_from_joint_batch_dev(joints, ns):
    """Device plug-in MI of ``T`` joint tables of one shape ``(T, Kx, Ky)`` with row counts ``ns`` (length ``T``): one launch, one block per table. Returns a double array of ``T`` values,
    or None without CUDA."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    j = cp.ascontiguousarray(cp.asarray(joints, dtype=cp.int64))
    T, Kx, Ky = int(j.shape[0]), int(j.shape[1]), int(j.shape[2])
    if T == 0:
        return np.zeros(0)
    dj = j.reshape(-1)
    dn = cp.ascontiguousarray(cp.asarray(ns, dtype=cp.int64))
    px = cp.zeros(T * Kx, dtype=cp.int64)
    py = cp.zeros(T * Ky, dtype=cp.int64)
    out = cp.zeros(T, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kernel = _kernel(cp, "mi_from_joint_batch")
    threads = threads_for(kernel, Kx * Ky)
    kernel((T,), (threads,), (dj, cp.int32(Kx), cp.int32(Ky), dn, px, py, out), shared_mem=threads * 8)
    return out.get()


def _cuda(cp: Any) -> bool:
    """Return True when cupy reports at least one CUDA device, False when the query fails or finds none."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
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
    j = cp.ascontiguousarray(cp.asarray(joint, dtype=cp.int64))
    Kx, Ky = int(j.shape[0]), int(j.shape[1])
    N = int(j.sum()) if n is None else int(n)
    if N <= 0 or Kx == 0 or Ky == 0:
        return 0.0
    dj = j.ravel()
    px, py, out = _scratch(cp, Kx, Ky)
    kernel = _kernel(cp, "mi_from_joint")
    threads = threads_for(kernel, Kx * Ky)
    kernel((1,), (threads,), (dj, cp.int32(Kx), cp.int32(Ky), cp.int64(N), px, py, out), shared_mem=threads * 8)
    return float(out.get()[0])
