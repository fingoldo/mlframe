"""GPU twin of ``_bur_term.mi_pair``: plug-in I(X; Y) of two integer-coded columns, joint table counted with integer atomics, one fused block.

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

extern "C" __global__ void mi_pair(const long long* x, const long long* y, const long long n, const int Kx, const int Ky,
                                  long long* joint, long long* px, long long* py, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int KK = Kx * Ky;
    for (int idx = tid; idx < KK; idx += bd) joint[idx] = 0;
    for (int i = tid; i < Kx; i += bd) px[i] = 0;
    for (int j = tid; j < Ky; j += bd) py[j] = 0;
    __syncthreads();
    for (long long r = tid; r < n; r += bd) atomicAdd((unsigned long long*)&joint[x[r] * Ky + y[r]], 1ULL);
    __syncthreads();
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
        const long long v = joint[idx];
        if (v <= 0) continue;
        const long long a = px[idx / Ky];
        const long long b = py[idx % Ky];
        if (a <= 0 || b <= 0) continue;
        const {ACC} p = ({ACC})v / n_f;
        mi += p * log(p * n_f / (({ACC})a * ({ACC})b / n_f));
    }
    const {ACC} tot = blk_sum(mi, red);
    if (tid == 0) out[0] = tot > 0.0 ? tot : 0.0;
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
    """Return True when cupy reports at least one CUDA device, False on any error."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
        return False


def mi_pair_dev(x, y, K_x, K_y):
    """Device twin of ``_bur_term.mi_pair``: plug-in I(X; Y) of two integer-coded columns as a float (0.0 for empty input), or None without CUDA."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    n = int(x.shape[0])
    if n <= 0:
        return 0.0
    kx, ky = int(K_x), int(K_y)
    dx = cp.ascontiguousarray(cp.asarray(x, dtype=cp.int64))
    dy = cp.ascontiguousarray(cp.asarray(y, dtype=cp.int64))
    joint = cp.zeros(kx * ky, dtype=cp.int64)
    px = cp.zeros(kx, dtype=cp.int64)
    py = cp.zeros(ky, dtype=cp.int64)
    out = cp.zeros(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kernel = _kernel(cp, "mi_pair")
    threads = threads_for(kernel, max(n, kx * ky))
    kernel((1,), (threads,), (dx, dy, cp.int64(n), cp.int32(kx), cp.int32(ky), joint, px, py, out), shared_mem=threads * 8)
    return float(out.get()[0])


__all__ = ["mi_pair_dev"]
