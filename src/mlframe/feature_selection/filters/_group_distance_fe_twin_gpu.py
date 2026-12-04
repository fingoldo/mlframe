"""GPU twins of the group-distance statistics of ``_group_distance_fe``: the KL divergence of a group's bin counts from the global histogram, and the per-group Wasserstein-1 distance to the sorted global column.

``kl_from_bin_counts_dev`` is one block per group. It reduces the two Laplace-smoothed normalisers, then the ``p log(p / q)`` sum, in double.

``wasserstein1_groups_dev`` never sorts a group on the host. Every finite value gets the key ``(group << 32) | rank``, where the rank is its lower bound in the global sorted column, and one bitonic sort of the packed keys (``_gpu_bitonic_rank``) lays out each group's values contiguously and in value order. ``group_w1`` is one block per group. It evaluates the integral of ``|F_group - F_global|`` over the merged support with the two-pointer's values, read as lower and upper bound searches: each distinct support point contributes ``|F_u(p) - F_v(p)| * (q - p)`` where ``q`` is the next distinct value, and a point present in both sets is counted once, from the group side.

Type-generic source: ``{REAL}`` is the type of the counts and of the sorted global column. The statistics are double (``acc_t``), as the KS and KL statistics are compared at full precision. Selection equivalence is the bar.

Device memory: one column and its group ids per call (a column block of width one), the sorted global values and, for the Wasserstein distance, a power-of-two key array of the column; the group tables are one row per group.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import sort_u64_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_KL_EPS = 1e-9
_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the normalisers, the KL sum and the Wasserstein integral are accumulated in 64-bit

__device__ acc_t block_sum(acc_t v, acc_t* red)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const acc_t r = red[0];
    __syncthreads();
    return r;
}

extern "C" __global__ void kl_from_bin_counts(const {REAL}* __restrict__ g_counts, const {REAL}* __restrict__ global_hist, const int B,
        const acc_t eps, {ACC}* __restrict__ out)
{
    extern __shared__ unsigned char smem[];
    acc_t* red = (acc_t*)smem;
    const int g = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    const {REAL}* gc = g_counts + (long long)g * B;
    acc_t sp = 0, sq = 0;
    for (int b = tid; b < B; b += bd) {
        sp += (acc_t)gc[b] + eps;
        sq += (acc_t)global_hist[b] + eps;
    }
    const acc_t Sp = block_sum(sp, red);
    const acc_t Sq = block_sum(sq, red);
    acc_t kl = 0;
    for (int b = tid; b < B; b += bd) {
        const acc_t p = ((acc_t)gc[b] + eps) / Sp;
        const acc_t q = ((acc_t)global_hist[b] + eps) / Sq;
        kl += p * log(p / q);
    }
    kl = block_sum(kl, red);
    if (tid == 0) out[g] = kl;
}

__device__ long long lb_real(const {REAL}* a, long long n, acc_t v)
{
    long long lo = 0, hi = n;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if ((acc_t)a[mid] < v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

__device__ long long ub_real(const {REAL}* a, long long n, acc_t v)
{
    long long lo = 0, hi = n;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if ((acc_t)a[mid] <= v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

__device__ long long lb_key(const unsigned long long* K, long long lo, long long hi, unsigned long long key)
{
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if (K[mid] < key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

extern "C" __global__ void wasserstein_keys(const {REAL}* __restrict__ x, const int* __restrict__ gid, const long long n,
        const {REAL}* __restrict__ gs, const long long nv, unsigned long long* __restrict__ keys)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const long long r = lb_real(gs, nv, (acc_t)x[i]);
    keys[i] = ((unsigned long long)(unsigned int)gid[i] << 32) | (unsigned long long)r;
}

extern "C" __global__ void group_w1(const unsigned long long* __restrict__ K, const long long n, const long long nv, const {REAL}* __restrict__ gs,
        const int G, {ACC}* __restrict__ out)
{
    extern __shared__ unsigned char smem[];
    acc_t* red = (acc_t*)smem;
    const int g = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    if (g >= G) return;
    const unsigned long long gbase = (unsigned long long)g << 32;
    const unsigned long long mask = 0xffffffffULL;
    const long long start = lb_key(K, 0, n, gbase);
    const long long end = lb_key(K, 0, n, gbase + (1ULL << 32));
    const long long nu = end - start;
    acc_t total = 0;
    if (nu > 0 && nv > 0) {
        const acc_t Nu = (acc_t)nu, Nv = (acc_t)nv;
        for (long long e = start + tid; e < end; e += bd) {
            const bool last = (e + 1 == end) || (K[e + 1] != K[e]);
            if (!last) continue;
            const long long r = (long long)(K[e] & mask);
            const acc_t p = (acc_t)gs[r];
            const long long ub_u = e + 1 - start;
            const long long ub_v = ub_real(gs, nv, p);
            const acc_t d = fabs((acc_t)ub_u / Nu - (acc_t)ub_v / Nv);
            const bool hasU = (e + 1 < end), hasV = (ub_v < nv);
            if (!hasU && !hasV) continue;
            acc_t q;
            if (hasU && hasV) {
                const acc_t qu = (acc_t)gs[(long long)(K[e + 1] & mask)];
                const acc_t qv = (acc_t)gs[ub_v];
                q = qu < qv ? qu : qv;
            } else {
                q = hasU ? (acc_t)gs[(long long)(K[e + 1] & mask)] : (acc_t)gs[ub_v];
            }
            total += d * (q - p);
        }
        for (long long j = tid; j < nv; j += bd) {
            const bool last = (j + 1 == nv) || ((acc_t)gs[j + 1] != (acc_t)gs[j]);
            if (!last) continue;
            const acc_t p = (acc_t)gs[j];
            const long long r = lb_real(gs, nv, p);
            const unsigned long long key = gbase | (unsigned long long)r;
            const long long idx = lb_key(K, start, end, key);
            if (idx < end && K[idx] == key) continue;
            const long long ub_u = lb_key(K, start, end, key + 1) - start;
            const long long ub_v = j + 1;
            const acc_t d = fabs((acc_t)ub_u / Nu - (acc_t)ub_v / Nv);
            const long long nxt = lb_key(K, start, end, key + 1);
            const bool hasU = (nxt < end), hasV = (j + 1 < nv);
            if (!hasU && !hasV) continue;
            acc_t q;
            if (hasU && hasV) {
                const acc_t qu = (acc_t)gs[(long long)(K[nxt] & mask)];
                const acc_t qv = (acc_t)gs[j + 1];
                q = qu < qv ? qu : qv;
            } else {
                q = hasU ? (acc_t)gs[(long long)(K[nxt] & mask)] : (acc_t)gs[j + 1];
            }
            total += d * (q - p);
        }
    }
    total = block_sum(total, red);
    if (tid == 0) out[g] = total;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_NP_REAL = {"double": np.float64, "float": np.float32}  # Intentional float64: the double entry is the float64 criterion type


def _kernels(cp: Any, real: str) -> dict:
    """The KL and Wasserstein kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")  # Intentional float64: accumulator type
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[real] = {n: mod.get_function(n) for n in ("kl_from_bin_counts", "wasserstein_keys", "group_w1")}
        return _MODULES[real]  # type: ignore[no-any-return]


def _block(threads: int) -> int:
    """The largest power of two not above ``threads``."""
    b = 1
    while b * 2 <= max(1, threads):
        b *= 2
    return b


def kl_from_bin_counts_dev(g_counts: np.ndarray, global_hist: np.ndarray, real: str = "double") -> "np.ndarray | None":
    """Device twin of ``_kl_from_bin_counts``: ``KL(P_group || P_global)`` for every row of the ``(groups, bins)`` count matrix ``g_counts``; ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    K = _kernels(cp, real)
    gc = cp.ascontiguousarray(cp.asarray(g_counts, dtype=_NP_REAL[real]))
    gh = cp.ascontiguousarray(cp.asarray(global_hist, dtype=_NP_REAL[real]))
    G, B = int(gc.shape[0]), int(gc.shape[1])
    out = cp.zeros(G, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    bd = _block(threads_for(K["kl_from_bin_counts"], B))
    K["kl_from_bin_counts"]((G,), (bd,), (gc, gh, cp.int32(B), cp.float64(_KL_EPS), out), shared_mem=8 * bd)  # Intentional float64: the twin's statistic is compared with the host at double precision
    return out.get()  # type: ignore[no-any-return]


def wasserstein1_groups_dev(x: np.ndarray, gid: np.ndarray, n_groups: int, global_sorted: np.ndarray, real: str = "double") -> "np.ndarray | None":
    """Device twin of ``_wasserstein1`` over all groups: the Wasserstein-1 distance of each group's values to ``global_sorted``.

    ``x`` holds the finite values and ``gid`` their group ids in ``[0, n_groups)``; ``global_sorted`` is the ascending global column. Returns ``None`` without a
    usable device, and ``0`` for an empty group, as the host does.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    K = _kernels(cp, real)
    dt = _NP_REAL[real]
    gs = cp.ascontiguousarray(cp.asarray(global_sorted, dtype=dt))
    nv = int(gs.shape[0])
    xd = cp.ascontiguousarray(cp.asarray(x, dtype=dt))
    n = int(xd.shape[0])
    out = cp.zeros(int(n_groups), dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    if n == 0 or nv == 0:
        return out.get()  # type: ignore[no-any-return]
    gd = cp.ascontiguousarray(cp.asarray(gid, dtype=cp.int32))
    Nk = 2
    while Nk < n:
        Nk *= 2
    keys = cp.full((1, Nk), np.uint64(2**64 - 1), dtype=cp.uint64)
    t = threads_for(K["wasserstein_keys"], n)
    K["wasserstein_keys"](((n + t - 1) // t,), (t,), (xd, gd, cp.int64(n), gs, cp.int64(nv), keys[0]))
    sort_u64_rows(cp, keys, Nk)
    bd = _block(threads_for(K["group_w1"], nv))
    K["group_w1"]((int(n_groups),), (bd,), (keys[0], cp.int64(n), cp.int64(nv), gs, cp.int32(n_groups), out), shared_mem=8 * bd)
    return out.get()  # type: ignore[no-any-return]
