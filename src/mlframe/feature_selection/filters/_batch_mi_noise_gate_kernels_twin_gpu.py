"""GPU twin of ``_batch_mi_noise_gate_kernels.gate_from_mi``: per-column permutation fail count and the accept rule that zeroes a column whose count reaches max_failed; one block per column.

Type-generic source: ``{REAL}`` is the value type and ``{ACC}`` the accumulator; both are double here because the host statistic is compared at
double precision. Block size comes from ``threads_for``. The permutation matrix goes up in column blocks of at most ``_BLOCK_BYTES`` (the columns are independent).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._device_blocks import item_blocks
from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_BLOCK_BYTES = 256 << 20  # device bytes of one column block of the (P, K) permutation matrix

# literal-set-ok: numbers quoted in this kernel's source: its own measurement note, or a hash constant that must equal the host's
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

// coalescing-ok: one block per column reading the row-major matrix; timed against a transposed copy (n = 1000000, K = 8: 1.46 ms strided against 4.84 ms with the copy; K = 64: 27.2 against 38.9 ms)
extern "C" __global__ void gate_from_mi(const {REAL}* original_mi, const {REAL}* perm_mat, const long long P, const int K, const long long max_failed, {ACC}* fe_mi)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int k = blockIdx.x;
    const {REAL} om = original_mi[k];
    {ACC} cnt = 0.0;
    if (om > 0.0) {
        for (long long i = tid; i < P; i += bd) {
            if (perm_mat[i * (long long)K + k] >= om) cnt += 1.0;
        }
    }
    cnt = blk_sum(cnt, red);
    if (tid == 0) fe_mi[k] = (om > 0.0 && cnt >= ({ACC})max_failed) ? ({ACC})0 : ({ACC})om;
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


def gate_from_mi_dev(original_mi, perm_mat, npermutations, max_failed):
    """Device twin of ``gate_from_mi``. Column k is zeroed when its count of permuted MI values at or above original_mi[k] reaches max_failed, otherwise its
    original MI is kept. Returns a host double array of length K, or None without cupy or CUDA.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    om_h = np.ascontiguousarray(original_mi.get() if hasattr(original_mi, "get") else original_mi, dtype=np.float64).ravel()  # Intentional float64: the twin's statistic is compared with the host at double precision
    K = int(om_h.shape[0])
    P = int(npermutations)
    result = np.zeros(K, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    if K == 0:
        return result
    pm_h = perm_mat if hasattr(perm_mat, "shape") else np.asarray(perm_mat)
    kernel = _kernel(cp, "gate_from_mi")
    threads = threads_for(kernel, max(1, P))
    # column blocks: the columns are independent, so the device holds at most _BLOCK_BYTES of the (P, width) permutation block at once whatever K is
    for c0, c1 in item_blocks(cp, K, (P + 2) * 8, _BLOCK_BYTES):
        w = c1 - c0
        om = cp.ascontiguousarray(cp.asarray(om_h[c0:c1], dtype=cp.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
        pm = cp.ascontiguousarray(cp.asarray(pm_h[:P, c0:c1], dtype=cp.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
        out = cp.zeros(w, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        kernel((w,), (threads,), (om, pm.ravel(), cp.int64(P), cp.int32(w), cp.int64(int(max_failed)), out), shared_mem=threads * 8)
        result[c0:c1] = out.get()
    return result
    return out.get()


__all__ = ["gate_from_mi_dev"]
