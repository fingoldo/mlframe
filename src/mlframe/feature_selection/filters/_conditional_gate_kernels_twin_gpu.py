"""GPU twin of ``_conditional_gate_kernels.gate_mask``: fused (n, n_tau) block feats[i, j] = av[i] if cv[i] > taus[j] else av[i] * 0, one thread per output cell.

Type-generic source: ``{REAL}`` is the value type and ``{ACC}`` the accumulator; both are double here because the host statistic is compared at
double precision. Block size comes from ``threads_for``. The columns go up in row blocks of at most ``_BLOCK_BYTES`` (the rows are independent).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._device_blocks import item_blocks
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of the two columns and their (rows, n_tau) gate block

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
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, name: str) -> Any:
    """The fused kernel compiled once; ``{REAL}`` and ``{ACC}`` are double on every device."""
    with _CACHE_LOCK:
        if name not in _MODULES:
            code = _SRC.replace("{ACC}", "double").replace("{REAL}", "double")
            _MODULES[name] = cp.RawModule(code=code, options=("--std=c++14",)).get_function(name)
        return _MODULES[name]


def _cuda(cp: Any) -> bool:
    """Return True when CuPy reports at least one CUDA device; any error while querying the runtime counts as no device."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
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
    f = cp.float64  # Intentional float64: the twin's statistic is compared with the host at double precision
    cv_h = cv if hasattr(cv, "shape") else np.asarray(cv)
    av_h = av if hasattr(av, "shape") else np.asarray(av)
    t = cp.ascontiguousarray(cp.asarray(taus, dtype=f))
    n, k = int(av_h.shape[0]), int(t.shape[0])
    result = np.empty((n, k), dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    if n == 0 or k == 0:
        return result
    kernel = _kernel(cp, "gate_mask")
    # row blocks: the rows are independent, so the device holds at most _BLOCK_BYTES of one block of the two columns and their (rows, n_tau) gate block at once whatever n is
    for r0, r1 in item_blocks(cp, n, (2 + k) * 8, _BLOCK_BYTES):
        rows = r1 - r0
        c = cp.ascontiguousarray(cp.asarray(cv_h[r0:r1], dtype=f))
        a = cp.ascontiguousarray(cp.asarray(av_h[r0:r1], dtype=f))
        out = cp.empty((rows, k), dtype=f)
        threads = threads_for(kernel, rows * k)
        kernel(((rows * k + threads - 1) // threads,), (threads,), (c, a, t, cp.int64(rows), cp.int32(k), out))
        result[r0:r1] = out.get()
    return result


__all__ = ["gate_mask_dev"]
