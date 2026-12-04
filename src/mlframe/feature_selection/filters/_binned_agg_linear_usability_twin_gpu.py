"""GPU twin of ``_binned_agg_linear_usability.standardise``: column centred and scaled by its finite-entry mean and standard deviation, one fused block.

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

extern "C" __global__ void standardise(const {REAL}* col, const long long m, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    {ACC} cnt = 0.0, tot = 0.0;
    for (long long i = tid; i < m; i += bd) {
        const {ACC} v = ({ACC})col[i];
        if (isfinite(v)) { cnt += 1.0; tot += v; }
    }
    cnt = blk_sum(cnt, red);
    tot = blk_sum(tot, red);
    const {ACC} mean = cnt > 0.0 ? tot / cnt : 0.0;
    {ACC} sq = 0.0;
    for (long long i = tid; i < m; i += bd) {
        const {ACC} v = ({ACC})col[i];
        if (isfinite(v)) { const {ACC} d = v - mean; sq += d * d; }
    }
    sq = blk_sum(sq, red);
    const {ACC} sd = cnt > 0.0 ? sqrt(sq / cnt) : 0.0;
    for (long long i = tid; i < m; i += bd) {
        const {ACC} v = ({ACC})col[i];
        out[i] = (sd > 0.0 && isfinite(v)) ? (v - mean) / sd : 0.0;
    }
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
    """True when CuPy reports at least one CUDA device; False if the query raises."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
        return False


def standardise_dev(col):
    """Device twin of ``standardise`` for one column: centred by the mean and scaled by the standard deviation of its finite entries, as a host double array.

    Non-finite entries and a column with zero spread come out as 0. Returns ``None`` without CUDA.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    c = np.ascontiguousarray(col, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    m = int(c.shape[0])
    dc = cp.asarray(c)
    out = cp.zeros(m, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    if m == 0:
        return out.get()
    kernel = _kernel(cp, "standardise")
    threads = threads_for(kernel, m)
    kernel((1,), (threads,), (dc, cp.int64(m), out), shared_mem=threads * 8)
    return out.get()


__all__ = ["standardise_dev"]
