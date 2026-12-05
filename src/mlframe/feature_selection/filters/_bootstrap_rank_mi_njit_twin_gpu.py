"""GPU twin of ``_bootstrap_rank_mi_njit.mi_of_hist``: plug-in MI of a (bins, classes) count table over m rows; marginals by atomics, one fused block.

Type-generic source: ``{REAL}`` is the value type and ``{ACC}`` the accumulator; both are double here because the host statistic is compared at
double precision. Block size comes from ``threads_for``.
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

extern "C" __global__ void mi_of_hist(const long long* hist, const int nb, const int nc, const long long m,
                                     long long* hx, long long* hy, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    for (int i = tid; i < nb; i += bd) hx[i] = 0;
    for (int c = tid; c < nc; c += bd) hy[c] = 0;
    __syncthreads();
    const int NN = nb * nc;
    for (int idx = tid; idx < NN; idx += bd) {
        const long long v = hist[idx];
        if (v > 0) {
            atomicAdd((unsigned long long*)&hx[idx / nc], (unsigned long long)v);
            atomicAdd((unsigned long long*)&hy[idx % nc], (unsigned long long)v);
        }
    }
    __syncthreads();
    const {ACC} n_f = ({ACC})m;
    const {ACC} log_n = log(n_f);
    {ACC} mi = 0.0;
    for (int idx = tid; idx < NN; idx += bd) {
        const long long nxy = hist[idx];
        if (nxy == 0) continue;
        const long long a = hx[idx / nc];
        const long long b = hy[idx % nc];
        if (a == 0 || b == 0) continue;
        mi += (({ACC})nxy / n_f) * (log(({ACC})nxy) + log_n - log(({ACC})a) - log(({ACC})b));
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
    """Return True when cupy reports at least one CUDA device, False when the query fails or finds none."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
        return False


def mi_of_hist_dev(hist, m):
    """Device twin of the mutual information of a 2-D joint count table ``hist`` with total count ``m``. Returns the MI as a Python float, or None without CUDA."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    h = np.ascontiguousarray(hist, dtype=np.int64)
    nb, nc = int(h.shape[0]), int(h.shape[1])
    dh = cp.asarray(h.ravel())
    hx = cp.zeros(nb, dtype=cp.int64)
    hy = cp.zeros(nc, dtype=cp.int64)
    out = cp.zeros(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kernel = _kernel(cp, "mi_of_hist")
    threads = threads_for(kernel, max(1, nb * nc))
    kernel((1,), (threads,), (dh, cp.int32(nb), cp.int32(nc), cp.int64(int(m)), hx, hy, out), shared_mem=threads * 8)
    return float(out.get()[0])


__all__ = ["mi_of_hist_dev"]
