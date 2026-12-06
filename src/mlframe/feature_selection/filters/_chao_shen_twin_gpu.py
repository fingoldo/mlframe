"""GPU twin of ``_chao_shen._joint_chao_shen_mi_njit``: the Chao-Shen mutual information of a joint count table, in one fused launch.

One block reads the ``(K_x, K_y)`` count table. It forms the row and column marginals with exact integer atomics, takes the shared Good-Turing
coverage from the joint table, and evaluates the three coverage-corrected entropies (joint, row, column) by block reductions. A marginal
whose singletons are re-estimated locally falls back to the plug-in term when its coverage is at most 1e-12, as the host does.

Type-generic source: ``{ACC}`` is the accumulator of the entropy sums; the host compares the MI with zero and uses it in an argmax, so the
accumulator stays at double precision. Block size comes from ``threads_for``; the reduction buffer is dynamic shared memory of that size.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
__device__ {ACC} block_sum_cs({ACC} v, {ACC}* red)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    int p = 1;
        while (p * 2 <= blockDim.x) p *= 2;
        if (tid + p < blockDim.x) red[tid] += red[tid + p];
        __syncthreads();
    for (int st = p / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const {ACC} r = red[0];
    __syncthreads();
    return r;
}

__device__ {ACC} cs_entropy_dev(const long long* c, const int L, const {ACC} cov, {ACC}* red)
{
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    {ACC} N = 0.0, f1 = 0.0;
    for (int i = tid; i < L; i += bd) {
        const long long v = c[i];
        if (v > 0) {
            N += ({ACC})v;
            if (v == 1) f1 += 1.0;
        }
    }
    N = block_sum_cs(N, red);
    f1 = block_sum_cs(f1, red);
    if (N <= 0.0) return 0.0;
    const {ACC} C = cov >= 0.0 ? cov : 1.0 - f1 / N;
    {ACC} h = 0.0;
    if (C <= 1e-12) {
        for (int i = tid; i < L; i += bd) {
            const long long v = c[i];
            if (v > 0) {
                const {ACC} p = ({ACC})v / N;
                h -= p * log(p);
            }
        }
    } else {
        for (int i = tid; i < L; i += bd) {
            const long long v = c[i];
            if (v <= 0) continue;
            const {ACC} p_emp = ({ACC})v / N;
            const {ACC} pa = C * p_emp;
            if (pa <= 0.0) continue;
            const {ACC} denom = pa >= 1.0 ? 1.0 : -expm1(N * log1p(-pa));
            if (denom <= 0.0) continue;
            h -= pa * log(pa) / denom;
        }
    }
    h = block_sum_cs(h, red);
    return h > 0.0 ? h : 0.0;
}

extern "C" __global__ void chao_shen_mi_{REAL}(const long long* __restrict__ joint, const int Kx, const int Ky,
                                              long long* rows, long long* cols, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    __shared__ {ACC} s_cov;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int KK = Kx * Ky;
    for (int i = tid; i < Kx; i += bd) rows[i] = 0;
    for (int j = tid; j < Ky; j += bd) cols[j] = 0;
    __syncthreads();
    {ACC} N = 0.0, f1 = 0.0;
    for (int idx = tid; idx < KK; idx += bd) {
        const long long v = joint[idx];
        if (v > 0) {
            atomicAdd((unsigned long long*)&rows[idx / Ky], (unsigned long long)v);
            atomicAdd((unsigned long long*)&cols[idx % Ky], (unsigned long long)v);
            N += ({ACC})v;
            if (v == 1) f1 += 1.0;
        }
    }
    N = block_sum_cs(N, red);
    f1 = block_sum_cs(f1, red);
    if (tid == 0) {
        const {ACC} C = N > 0.0 ? 1.0 - f1 / N : 0.0;
        s_cov = C <= 1e-12 ? -1.0 : C;
    }
    __syncthreads();
    const {ACC} Hxy = cs_entropy_dev(joint, KK, s_cov, red);
    const {ACC} Hx = cs_entropy_dev(rows, Kx, s_cov, red);
    const {ACC} Hy = cs_entropy_dev(cols, Ky, s_cov, red);
    if (tid == 0) {
        const {ACC} mi = Hx + Hy - Hxy;
        out[0] = mi > 0.0 ? mi : 0.0;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The fused kernel, compiled once; the accumulator is double on every device."""
    with _CACHE_LOCK:
        if "double" not in _MODULES:
            _MODULES["double"] = cp.RawModule(code=_SRC.replace("{ACC}", "double").replace("{REAL}", "double"), options=("--std=c++14",)).get_function(
                "chao_shen_mi_double"
            )
        return _MODULES["double"]


def chao_shen_mi_dev(joint: np.ndarray) -> "float | None":
    """Chao-Shen MI of a ``(K_x, K_y)`` joint count table on the device, equal to ``_chao_shen._joint_chao_shen_mi_njit(joint)``.

    Returns ``None`` when no CUDA device is usable, so the host path stays in charge.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    try:
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return None
    except Exception as exc:  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        logger.debug("chao_shen_mi_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    joint = cp.ascontiguousarray(cp.asarray(joint, dtype=cp.int64))
    kx, ky = int(joint.shape[0]), int(joint.shape[1])
    if kx < 1 or ky < 1:
        return 0.0
    dev = joint.ravel()
    rows = cp.zeros(kx, dtype=cp.int64)
    cols = cp.zeros(ky, dtype=cp.int64)
    out = cp.zeros(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kernel = _kernel(cp)
    threads = threads_for(kernel, kx * ky)
    kernel((1,), (threads,), (dev, cp.int32(kx), cp.int32(ky), rows, cols, out), shared_mem=threads * 8)
    return float(out.get()[0])


__all__ = ["chao_shen_mi_dev"]
