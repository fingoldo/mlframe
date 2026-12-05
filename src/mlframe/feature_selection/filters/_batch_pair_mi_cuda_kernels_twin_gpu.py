"""GPU twin of ``_batch_pair_mi_cuda_kernels.mi_from_joint_counts``: per-pair MI finalize from joint and marginal counts; one block per pair reduces its (card x classes) cells.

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

extern "C" __global__ void mi_pairs(const long long* joint, const long long* fx, const {REAL}* freqs_y, const long long* joint_cards,
                                   const int max_card, const int ncy, const {REAL} inv_n, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int p = blockIdx.x;
    const int card = (int)joint_cards[p];
    {ACC} total = 0.0;
    for (int idx = tid; idx < card * ncy; idx += bd) {
        const int i = idx / ncy;
        const int j = idx % ncy;
        const long long fxv = fx[(long long)p * max_card + i];
        if (fxv == 0) continue;
        const long long jc = joint[((long long)p * max_card + i) * ncy + j];
        if (jc == 0) continue;
        const {ACC} prob_y = freqs_y[j];
        if (!(prob_y > 0.0)) continue;
        const {ACC} prob_x = ({ACC})fxv * inv_n;
        const {ACC} jf = ({ACC})jc * inv_n;
        total += jf * log(jf / (prob_x * prob_y));
    }
    total = blk_sum(total, red);
    if (tid == 0) out[p] = total;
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


def mi_from_joint_counts_dev(joint_counts, fx_counts, freqs_y, n_samples, joint_cards):
    """Device twin of ``_batch_pair_mi_cuda_kernels.mi_from_joint_counts``: per-pair MI of the counts, double array of length P, or None without CUDA."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    jc = np.ascontiguousarray(joint_counts, dtype=np.int64)
    P, max_card, ncy = int(jc.shape[0]), int(jc.shape[1]), int(jc.shape[2])
    out = cp.zeros(P, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    if P == 0:
        return out.get()
    djc = cp.asarray(jc.ravel())
    dfx = cp.asarray(np.ascontiguousarray(fx_counts, dtype=np.int64).ravel())
    dfy = cp.asarray(np.ascontiguousarray(freqs_y, dtype=np.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    dcards = cp.asarray(np.ascontiguousarray(joint_cards, dtype=np.int64))
    kernel = _kernel(cp, "mi_pairs")
    threads = threads_for(kernel, max(1, max_card * ncy))
    kernel((P,), (threads,), (djc, dfx, dfy, dcards, cp.int32(max_card), cp.int32(ncy), cp.float64(1.0 / float(n_samples)), out), shared_mem=threads * 8)  # Intentional float64: the twin's statistic is compared with the host at double precision
    return out.get()


__all__ = ["mi_from_joint_counts_dev"]
