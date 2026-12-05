"""GPU twin of ``_group_joint_mi`` and ``_group_blocked_mi`` (``info_theory._group_mi``): the per-group plug-in MI of ``(x, y)`` and its size-weighted combination.

One block per group. The block builds the group's joint table in shared memory with integer atomics (exact in any order), skips a missing code (``< 0``), and
rejects the group when it has fewer than ``min_rows`` rows or fewer than ``min_rows`` valid rows, as the host does. The MI is a strided sum over the cells in
shared memory with a thread-0 fold, Miller-Madow applied when ``use_mm`` and clamped at zero then. ``group_blocked_combine`` is a single thread that folds the
per-group values into the weighted mean, returning NaN when no group qualifies. The shared table is sized from ``K_x * K_y``; a table above 48 KB returns
``None`` so the caller keeps the host path. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from .._twin_launch import threads_for
import threading

_SHARED_LIMIT = 48 * 1024

_SRC = r"""
extern "C" __global__ void group_mi_blocks(const int* __restrict__ codes_x, const int* __restrict__ codes_y, const long long* __restrict__ sort_idx,
        const long long* __restrict__ offsets, const int K_x, const int K_y, const long long min_rows, const int use_mm,
        {ACC}* __restrict__ mi_g, long long* __restrict__ nv_g)
{
    const int g = blockIdx.x;
    extern __shared__ unsigned char smem[];
    int* cnt = (int*)smem;
    int* mx = cnt + K_x * K_y;
    int* my = mx + K_x;
    int* nvp = my + K_y;
    const int ints = K_x * K_y + K_x + K_y + 1;
    {ACC}* part = ({ACC}*)(smem + (((size_t)ints * 4 + 7) & ~(size_t)7));
    const int tid = threadIdx.x, bd = blockDim.x;
    for (int c = tid; c < ints; c += bd) cnt[c] = 0;
    __syncthreads();
    const long long lo = offsets[g], hi = offsets[g + 1];
    const {ACC} nan_v = __longlong_as_double(0x7FF8000000000000LL);
    if (hi - lo < min_rows) {
        if (tid == 0) { mi_g[g] = nan_v; nv_g[g] = -1; }
        return;
    }
    for (long long k = lo + tid; k < hi; k += bd) {
        const long long row = sort_idx[k];
        const int cx = codes_x[row], cy = codes_y[row];
        if (cx < 0 || cy < 0) continue;
        atomicAdd(&cnt[cx * K_y + cy], 1);
        atomicAdd(&mx[cx], 1);
        atomicAdd(&my[cy], 1);
        atomicAdd(nvp, 1);
    }
    __syncthreads();
    const int nv = *nvp;
    if (nv < min_rows) {
        if (tid == 0) { mi_g[g] = nan_v; nv_g[g] = -1; }
        return;
    }
    const {ACC} inv = 1.0 / (({ACC})nv);
    {ACC} acc = 0;
    for (int c = tid; c < K_x * K_y; c += bd) {
        const int jc = cnt[c];
        if (jc != 0) {
            const int i = c / K_y, j = c - i * K_y;
            const {ACC} jf = ({ACC})jc * inv;
            acc += jf * log(jf / ((({ACC})mx[i] * inv) * (({ACC})my[j] * inv)));
        }
    }
    part[tid] = acc;
    __syncthreads();
    if (tid == 0) {
        {ACC} mi = 0;
        for (int t = 0; t < bd; ++t) mi += part[t];
        if (use_mm) {
            int kx = 0, ky = 0;
            for (int i = 0; i < K_x; ++i) if (mx[i] > 0) ++kx;
            for (int j = 0; j < K_y; ++j) if (my[j] > 0) ++ky;
            if (kx > 1 && ky > 1) mi -= ({ACC})((kx - 1) * (ky - 1)) / (2.0 * ({ACC})nv);
            if (mi < 0.0) mi = 0.0;
        }
        mi_g[g] = mi;
        nv_g[g] = nv;
    }
}

extern "C" __global__ void group_blocked_combine(const {ACC}* __restrict__ mi_g, const long long* __restrict__ nv_g, const long long n_groups,
        const int size_weighted, {ACC}* __restrict__ out)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    {ACC} tm = 0, tw = 0;
    for (long long g = 0; g < n_groups; ++g) {
        if (nv_g[g] < 0) continue;
        const {ACC} w = size_weighted ? ({ACC})nv_g[g] : ({ACC})1;
        tm += w * mi_g[g];
        tw += w;
    }
    out[0] = (tw <= 0) ? __longlong_as_double(0x7FF8000000000000LL) : tm / tw;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _mods(cp: Any, acc: str) -> dict:
    """The two kernels compiled once per accumulator type."""
    with _CACHE_LOCK:
        if acc not in _MODULES:
            mod = cp.RawModule(code=_SRC.replace("{ACC}", acc), options=("--std=c++14",))
            _MODULES[acc] = {"blocks": mod.get_function("group_mi_blocks"), "combine": mod.get_function("group_blocked_combine")}
        return _MODULES[acc]  # type: ignore[no-any-return]


def group_blocked_mi_dev(codes_x: np.ndarray, codes_y: np.ndarray, sort_idx: np.ndarray, group_offsets: np.ndarray, K_x: int, K_y: int, min_rows: int,
                         size_weighted: bool, use_mm: bool) -> "float | None":
    """Device twin of ``_group_blocked_mi``: the (size-weighted) mean over the qualifying groups of the per-group MI, NaN when none qualifies; ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    n_groups = len(group_offsets) - 1
    if n_groups <= 0:
        return float("nan")
    shared = ((int(K_x) * int(K_y) + int(K_x) + int(K_y) + 1) * 4 + 7) // 8 * 8
    # Intentional float64: the per-group MI and the weighted mean are compared at double precision
    K = _mods(cp, "double")
    bd = threads_for(K["blocks"], int(sort_idx.size))
    shared += bd * 8
    if shared > _SHARED_LIMIT:
        return None
    d_cx = cp.ascontiguousarray(cp.asarray(codes_x, dtype=cp.int32))
    d_cy = cp.ascontiguousarray(cp.asarray(codes_y, dtype=cp.int32))
    d_si = cp.ascontiguousarray(cp.asarray(sort_idx, dtype=cp.int64))
    d_off = cp.ascontiguousarray(cp.asarray(group_offsets, dtype=cp.int64))
    mi_g = cp.empty(n_groups, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    nv_g = cp.empty(n_groups, dtype=cp.int64)
    out = cp.empty(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    K["blocks"]((n_groups,), (bd,), (d_cx, d_cy, d_si, d_off, cp.int32(K_x), cp.int32(K_y), cp.int64(int(min_rows)), cp.int32(int(bool(use_mm))),
                                    mi_g, nv_g), shared_mem=shared)
    K["combine"]((1,), (1,), (mi_g, nv_g, cp.int64(n_groups), cp.int32(int(bool(size_weighted))), out))
    return float(out.get()[0])
