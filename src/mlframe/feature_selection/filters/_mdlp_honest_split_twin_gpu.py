"""GPU twin of the split scorer of ``_mdlp_honest_njit`` (``_mdlp_best_split_inc_njit``): the best MDLP cut of one sorted column, one block per segment.

The host scorer walks the sorted rows once, moving one row from the right side to the left, and keeps the first candidate with the largest gain. The
device version computes the same quantities without the sequential walk:

1. the class totals of the segment by shared-memory atomics, and the entropy of the segment from them (``h_full``);
2. the prefix counts of every class by a block inclusive scan of the class indicator, one scan per class, accumulating ``S_l = sum_k c_k log c_k`` of the
   left side and ``S_r`` of the right side at every candidate;
3. the candidate gains ``h_full - (n_l log n_l - S_l + n_r log n_r - S_r) / n`` for the candidates that pass the host's rules (both sides at least
   ``min_split_size``, a class boundary, distinct ``x``), and a tree argmax whose tie rule is the host's (the first index with the largest gain wins).

Several segments are scored in one launch: ``seg_off`` and ``seg_len`` index a concatenation of sorted columns. Returns ``None`` without a usable CUDA
device or for non-finite ``x`` or labels outside ``[0, n_classes)``.

Type-generic source: ``{REAL}`` is the type of the sorted values (compared for distinct ``x``), ``{ACC}`` the type of the entropies, the ``k log k`` sums
and the gains. Both are double here, because the gains are compared with the host's double gains to round-off; the ``{REAL}`` line is marked.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
__device__ {ACC} xlogx(long long k)
{
    return k > 0 ? ({ACC})k * log(({ACC})k) : ({ACC})0;
}

extern "C" __global__ void mdlp_split_scan(const {REAL}* __restrict__ xs_all, const int* __restrict__ ys_all,
        const long long* __restrict__ seg_off, const long long* __restrict__ seg_len, const int C, const long long min_split,
        {ACC}* __restrict__ Sl_all, {ACC}* __restrict__ Sr_all,
        long long* __restrict__ o_idx, {ACC}* __restrict__ o_gain, {ACC}* __restrict__ o_h, long long* __restrict__ o_nl, long long* __restrict__ o_nr)
{
    const int item = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    const long long off = seg_off[item], n = seg_len[item];
    extern __shared__ unsigned char smem[];
    {ACC}* sg = ({ACC}*)smem;
    {ACC}* sh = sg + bd;
    int* si = (int*)(sh + 4);
    int* tot = si + bd;
    int* sv = tot + C;
    if (tid == 0) { sv[0] = 0; sv[1] = 0; }
    for (int c = tid; c < C; c += bd) tot[c] = 0;
    __syncthreads();
    for (long long i = tid; i < n; i += bd) atomicAdd(&tot[ys_all[off + i]], 1);
    __syncthreads();
    if (tid == 0) {
        int nc = 0;
        {ACC} sum_t = 0;
        for (int c = 0; c < C; ++c) {
            if (tot[c] > 0) { ++nc; sum_t += xlogx(tot[c]); }
        }
        const {ACC} h = n > 0 ? (xlogx(n) - sum_t) / ({ACC})n : ({ACC})0;
        sh[0] = h;
        bool skip = n < 2 * min_split;
        if (!skip && (nc <= 1 || h <= 0)) skip = true;
        sv[1] = skip ? 1 : 0;
    }
    __syncthreads();
    const bool skip = sv[1] != 0;
    if (!skip) {
        for (long long i = tid; i < n; i += bd) { Sl_all[off + i] = 0; Sr_all[off + i] = 0; }
        __syncthreads();
        for (int c = 0; c < C; ++c) {
            const int tc = tot[c];
            if (tc == 0) continue;
            if (tid == 0) sv[0] = 0;
            __syncthreads();
            for (long long b0 = 0; b0 < n - 1; b0 += bd) {
                const long long i = b0 + tid;
                si[tid] = (i < n - 1 && ys_all[off + i] == c) ? 1 : 0;
                __syncthreads();
                for (int d = 1; d < bd; d <<= 1) {
                    const int v = (tid >= d) ? si[tid - d] : 0;
                    __syncthreads();
                    si[tid] += v;
                    __syncthreads();
                }
                const int carry = sv[0];
                const int pref = carry + si[tid];
                if (i < n - 1) {
                    Sl_all[off + i] += xlogx(pref);
                    Sr_all[off + i] += xlogx(tc - pref);
                }
                __syncthreads();
                if (tid == bd - 1) sv[0] = carry + si[tid];
                __syncthreads();
            }
        }
    }
    {ACC} lg = -1e300;
    int li = -1;
    if (!skip) {
        const {ACC} h_full = sh[0];
        const {ACC} n_f = ({ACC})n;
        for (long long i = tid; i < n - 1; i += bd) {
            const long long nl = i + 1, nr = n - nl;
            if (nl < min_split || nr < min_split) continue;
            if (ys_all[off + i] == ys_all[off + i + 1]) continue;
            if (xs_all[off + i] == xs_all[off + i + 1]) continue;
            const {ACC} h_split = (xlogx(nl) - Sl_all[off + i] + xlogx(nr) - Sr_all[off + i]) / n_f;
            const {ACC} g = h_full - h_split;
            if (li < 0 || g > lg) { lg = g; li = (int)i; }
        }
    }
    sg[tid] = lg;
    si[tid] = li;
    __syncthreads();
    for (int s = bd / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const int ia = si[tid], ib = si[tid + s];
            const {ACC} ga = sg[tid], gb = sg[tid + s];
            if (ib >= 0 && (ia < 0 || gb > ga || (gb == ga && ib < ia))) {
                sg[tid] = gb;
                si[tid] = ib;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int bi = skip ? -1 : si[0];
        o_idx[item] = bi;
        o_gain[item] = skip ? ({ACC})-1 : sg[0];
        o_h[item] = (n < 2 * min_split) ? ({ACC})0 : sh[0];
        o_nl[item] = bi >= 0 ? (long long)bi + 1 : 0;
        o_nr[item] = bi >= 0 ? n - ((long long)bi + 1) : 0;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_BUDGET_SCRATCH = 256 * 1024 * 1024


def _kernel(cp: Any, real: str) -> Any:
    """The split scan compiled for the value type ``real``, one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            # Intentional float64: the accumulators are double, so the gains agree with the host scorer to round-off
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function("mdlp_split_scan")
        return _MODULES[real]


def _block(threads: int) -> int:
    """The largest power of two not above ``threads`` (the tree argmax needs a power of two)."""
    b = 1
    while b * 2 <= max(1, threads):
        b *= 2
    return b


def best_split_batch_dev(xs_list: "list[np.ndarray]", ys_list: "list[np.ndarray]", n_classes: int, min_split_size: int) -> "list[tuple] | None":
    """Device twin of ``_mdlp_best_split_inc_njit`` over a batch of sorted segments.

    Each entry is ``(best_idx, best_gain, h_full, best_nl, best_nr)``, the host return value of one segment. ``None`` without a usable device.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: the sorted values are compared at double precision, as the host scorer does
    xs_h = [np.asarray(x, dtype=np.float64) for x in xs_list]
    ys_h = [np.asarray(y, dtype=np.int64) for y in ys_list]
    C = int(n_classes)
    for x, y in zip(xs_h, ys_h):
        if not np.isfinite(x).all() or (y < 0).any() or (y >= C).any():
            return None
    lens = np.asarray([x.shape[0] for x in xs_h], dtype=np.int64)
    offs = np.concatenate(([0], np.cumsum(lens)[:-1])).astype(np.int64) if lens.size else np.zeros(0, dtype=np.int64)
    total = int(lens.sum())
    if lens.size == 0:
        return []
    x_all = cp.asarray(np.concatenate(xs_h)) if total else cp.zeros(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    y_all = cp.asarray(np.concatenate(ys_h).astype(np.int32)) if total else cp.zeros(1, dtype=cp.int32)
    K = _kernel(cp, "double")
    bd = _block(threads_for(K, int(lens.max())))
    items = int(lens.size)
    Sl = cp.zeros(max(total, 1), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    Sr = cp.zeros(max(total, 1), dtype=cp.float64)
    o_idx = cp.zeros(items, dtype=cp.int64)
    o_gain = cp.zeros(items, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    o_h = cp.zeros(items, dtype=cp.float64)
    o_nl = cp.zeros(items, dtype=cp.int64)
    o_nr = cp.zeros(items, dtype=cp.int64)
    shared = bd * 8 + 4 * 8 + bd * 4 + C * 4 + 4 * 4
    K((items,), (bd,), (x_all, y_all, cp.asarray(offs), cp.asarray(lens), cp.int32(C), cp.int64(min_split_size), Sl, Sr, o_idx, o_gain, o_h, o_nl, o_nr),
      shared_mem=shared)
    idx, gain, h, nl, nr = (o.get() for o in (o_idx, o_gain, o_h, o_nl, o_nr))
    return [(int(idx[i]), float(gain[i]), float(h[i]), int(nl[i]), int(nr[i])) for i in range(items)]


def best_split_dev(x_sorted: np.ndarray, y_sorted: np.ndarray, n_classes: int, min_split_size: int) -> "tuple | None":
    """Device twin of ``_mdlp_best_split_inc_njit`` on one sorted segment: ``(best_idx, best_gain, h_full, best_nl, best_nr)`` or ``None``."""
    out = best_split_batch_dev([x_sorted], [y_sorted], n_classes, min_split_size)
    return None if out is None else out[0]
