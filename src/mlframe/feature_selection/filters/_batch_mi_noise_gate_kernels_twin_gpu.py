"""GPU twin of ``_batch_mi_noise_gate_kernels.gate_from_mi``: per-column permutation fail count and the accept rule that zeroes a column whose count reaches max_failed; one block per column.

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


def _kernel(cp: Any, name: str) -> Any:
    """The fused kernel compiled once; ``{REAL}`` and ``{ACC}`` are double on every device."""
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


def gate_from_mi_dev(original_mi, perm_mat, npermutations, max_failed):
    """Device twin of ``gate_from_mi``. Column k is zeroed when its count of permuted MI values at or above original_mi[k] reaches max_failed, otherwise its
    original MI is kept. Returns a host float64 array of length K, or None without cupy or CUDA.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    om = np.ascontiguousarray(original_mi, dtype=np.float64)
    K = int(om.shape[0])
    pm = np.ascontiguousarray(perm_mat, dtype=np.float64)
    P = int(npermutations)
    out = cp.zeros(K, dtype=cp.float64)
    if K == 0:
        return out.get()
    kernel = _kernel(cp, "gate_from_mi")
    threads = threads_for(kernel, max(1, P))
    kernel((K,), (threads,), (cp.asarray(om), cp.asarray(pm[:P].ravel()), cp.int64(P), cp.int32(K), cp.int64(int(max_failed)), out), shared_mem=threads * 8)
    return out.get()


__all__ = ["gate_from_mi_dev"]
