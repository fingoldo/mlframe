"""GPU twin of ``_mm_mi`` (``_grouped_agg_heldout_uplift``): the plug-in MI of two integer code vectors minus the Miller-Madow term ``(kx - 1)(ky - 1) / (2n)``.

Two fused launches per call. ``mm_joint_counts`` scatters the joint, row and column counts with integer atomics (exact in any order). ``mm_mi_reduce`` runs one
block: each thread sums ``c / n * log(c * n / (mx * my))`` over a strided share of the joint cells into shared memory, thread 0 folds the partials, counts the
occupied codes and applies the correction. The counts are integers, so only the reduction order differs from the host sum. Returns ``None`` without a usable
CUDA device or for a code outside ``[0, k)`` or ``[0, ky)``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void mm_joint_counts(const int* __restrict__ codes, const int* __restrict__ y, const long long n, const int k, const int ky,
        int* __restrict__ joint, int* __restrict__ mx, int* __restrict__ my)
{
    const long long r = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n) return;
    const int cx = codes[r], cy = y[r];
    atomicAdd(&joint[cx * ky + cy], 1);
    atomicAdd(&mx[cx], 1);
    atomicAdd(&my[cy], 1);
}

extern "C" __global__ void mm_mi_reduce(const int* __restrict__ joint, const int* __restrict__ mx, const int* __restrict__ my, const long long n,
        const int k, const int ky, {ACC}* __restrict__ out)
{
    if (blockIdx.x != 0) return;
    extern __shared__ unsigned char smem[];
    {ACC}* part = ({ACC}*)smem;
    const int tid = threadIdx.x, bd = blockDim.x;
    const {ACC} nf = ({ACC})n;
    {ACC} acc = 0;
    for (int c = tid; c < k * ky; c += bd) {
        const int jc = joint[c];
        if (jc != 0) {
            const int i = c / ky, j = c - i * ky;
            acc += ({ACC})jc / nf * log(({ACC})jc * nf / (({ACC})mx[i] * ({ACC})my[j]));
        }
    }
    part[tid] = acc;
    __syncthreads();
    if (tid == 0) {
        {ACC} mi = 0;
        for (int t = 0; t < bd; ++t) mi += part[t];
        int kx = 0, kc = 0;
        for (int i = 0; i < k; ++i) if (mx[i] > 0) ++kx;
        for (int j = 0; j < ky; ++j) if (my[j] > 0) ++kc;
        mi -= ({ACC})(max(kx - 1, 0) * max(kc - 1, 0)) / (2 * nf);
        out[0] = mi;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _mods(cp: Any, acc: str) -> dict:
    """The two kernels compiled once per accumulator type."""
    with _CACHE_LOCK:
        if acc not in _MODULES:
            mod = cp.RawModule(code=_SRC.replace("{ACC}", acc), options=("--std=c++14",))
            _MODULES[acc] = {"joint": mod.get_function("mm_joint_counts"), "reduce": mod.get_function("mm_mi_reduce")}
        return _MODULES[acc]  # type: ignore[no-any-return]


def mm_mi_dev(codes: np.ndarray, k: int, y: np.ndarray, ky: int) -> "float | None":
    """Device twin of ``_mm_mi``: Miller-Madow-corrected plug-in MI in nats as a float, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    c = cp.asarray(codes, dtype=cp.int64).ravel()
    t_ = cp.asarray(y, dtype=cp.int64).ravel()
    if c.size == 0 or c.size != t_.size or int(c.min()) < 0 or int(c.max()) >= k or int(t_.min()) < 0 or int(t_.max()) >= ky:
        return None
    # Intentional float64: the MI statistic is a score compared across candidates, kept at double precision
    K = _mods(cp, "double")
    n = int(c.size)
    d_c = c.astype(cp.int32)
    d_y = t_.astype(cp.int32)
    joint = cp.zeros(int(k) * int(ky), dtype=cp.int32)
    mx = cp.zeros(int(k), dtype=cp.int32)
    my = cp.zeros(int(ky), dtype=cp.int32)
    t = threads_for(K["joint"], n)
    K["joint"](((n + t - 1) // t,), (t,), (d_c, d_y, cp.int64(n), cp.int32(k), cp.int32(ky), joint, mx, my))
    out = cp.zeros(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    bd = threads_for(K["reduce"], int(k) * int(ky))
    K["reduce"]((1,), (bd,), (joint, mx, my, cp.int64(n), cp.int32(k), cp.int32(ky), out), shared_mem=bd * 8)
    return float(out.get()[0])
