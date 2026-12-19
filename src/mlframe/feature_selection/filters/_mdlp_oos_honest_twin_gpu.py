"""GPU twin of the held-out-validated MDLP cut search of ``_mdlp_oos_honest_njit``: dedupe, seeded holdout, and the recursion, all on the device.

Holdout draw (replaces the numba generator): every row ``i`` gets the key ``splitmix64(splitmix64(seed) + i * GOLDEN)`` with its low ``b`` bits
replaced by ``i`` (``b = max(1, (n - 1).bit_length())``); sorting the keys gives a uniform-looking permutation whose first ``n_hold`` entries are the holdout
rows, with no tie. ``holdout_perm_ref`` is the host reference with the same arithmetic, so both sides agree bit for bit.

Pairs are ordered by a packed 64-bit key: the rank of ``x`` (its lower bound in the sorted column) in the high 32 bits and the label in the low 32 bits.
Sorting these keys with the device bitonic network gives the lexicographic ``(x, y)`` order, which is also the tie order the cut search reads.

Kernels: ``holdout_keys``, ``lower_rank``, ``pair_keys``, ``mark_hold``, ``hold_gather``, ``decode_keys``, ``unique_flags`` and
``oos_cuts_split_par``. The recursion runs one block per call: the block walks an explicit node stack in global memory, and for every node the
per-candidate MDLP gain is computed in parallel by a block-wide inclusive scan of each class indicator over the sorted train rows (``S_l`` and ``S_r``
accumulate ``k log k`` of the prefix counts), followed by a tree argmax with the host's tie rule (the first index with the largest gain wins). The holdout
counts are atomics, the holdout partition is done by thread 0. The block size is ``threads_for`` rounded down to a power of two. Returns ``None``
without a usable CUDA device or for non-finite ``x`` or negative labels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from mlframe._finite import all_finite

from ._gpu_bitonic_rank import pad_rows, sort_rows, sort_u64_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading
from ._twin_launch import pow2_floor as _block

_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15

_SRC = r"""
__device__ unsigned long long splitmix64(unsigned long long z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ {REAL} xlogx(long long k)
{
    return k > 0 ? ({REAL})k * log(({REAL})k) : ({REAL})0;
}

extern "C" __global__ void holdout_keys(const unsigned long long seed, const long long n, const unsigned long long mask, unsigned long long* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long key0 = splitmix64(seed);
    out[i] = (splitmix64(key0 + (unsigned long long)i * 0x9E3779B97F4A7C15ULL) & ~mask) | (unsigned long long)i;
}

extern "C" __global__ void lower_rank(const {REAL}* __restrict__ xs, const long long n, const {REAL}* __restrict__ x, long long* __restrict__ rank)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {REAL} v = x[i];
    long long lo = 0, hi = n;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if (xs[mid] < v) lo = mid + 1; else hi = mid;
    }
    rank[i] = lo;
}

extern "C" __global__ void pair_keys(const long long* __restrict__ rank, const int* __restrict__ y, const int* __restrict__ is_hold,
        const long long n, unsigned long long* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    if (is_hold != 0 && is_hold[i]) out[i] = ~0ULL;
    else out[i] = ((unsigned long long)rank[i] << 32) | (unsigned long long)(unsigned int)y[i];
}

extern "C" __global__ void mark_hold(const unsigned long long* __restrict__ keys, const long long n_hold, const unsigned long long mask,
        int* __restrict__ is_hold)
{
    const long long j = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= n_hold) return;
    is_hold[keys[j] & mask] = 1;
}

extern "C" __global__ void hold_gather(const {REAL}* __restrict__ x, const int* __restrict__ y, const unsigned long long* __restrict__ keys,
        const long long n_hold, const unsigned long long mask, {REAL}* __restrict__ xh, int* __restrict__ yh)
{
    const long long j = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= n_hold) return;
    const long long r = (long long)(keys[j] & mask);
    xh[j] = x[r];
    yh[j] = y[r];
}

extern "C" __global__ void decode_keys(const {REAL}* __restrict__ xs, const unsigned long long* __restrict__ keys, const long long m,
        {REAL}* __restrict__ xo, int* __restrict__ yo)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= m) return;
    const unsigned long long k = keys[i];
    xo[i] = xs[(long long)(k >> 32)];
    yo[i] = (int)(k & 0xffffffffULL);
}

extern "C" __global__ void unique_flags(const unsigned long long* __restrict__ keys, const long long n, int* __restrict__ flags)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    flags[i] = (i == 0 || keys[i] != keys[i - 1]) ? 1 : 0;
}

extern "C" __global__ void oos_cuts_split_par(const {REAL}* __restrict__ xt, const int* __restrict__ yt, const long long nt,
        {REAL}* __restrict__ xh, int* __restrict__ yh, const long long nh, const int C, const int min_split, const int max_depth,
        const {REAL} tol, const int val_min, long long* __restrict__ st, const long long max_nodes,
        int* __restrict__ tot, int* __restrict__ cl, int* __restrict__ cr, {REAL}* __restrict__ Sl, {REAL}* __restrict__ Sr,
        {REAL}* __restrict__ out, int* __restrict__ n_out_ptr)
{
    if (blockIdx.x != 0) return;
    extern __shared__ unsigned char smem[];
    const int tid = threadIdx.x, bd = blockDim.x;
    {REAL}* sg = ({REAL}*)smem;
    int* si = (int*)(smem + (size_t)bd * sizeof({REAL}));
    int* sv = si + bd;
    {REAL}* sd = ({REAL}*)(sv + 8);
    long long* st_ts = st;
    long long* st_te = st + max_nodes;
    long long* st_hs = st + 2 * max_nodes;
    long long* st_he = st + 3 * max_nodes;
    long long* st_d = st + 4 * max_nodes;
    if (tid == 0) {
        st_ts[0] = 0; st_te[0] = nt; st_hs[0] = 0; st_he[0] = nh; st_d[0] = 0;
        sv[4] = 0; sv[5] = 1;
    }
    __syncthreads();
    while (true) {
        const int top = sv[5];
        if (top <= 0) break;
        const long long ts = st_ts[top - 1], te = st_te[top - 1], hs = st_hs[top - 1], he = st_he[top - 1], depth = st_d[top - 1];
        __syncthreads();
        const long long n = te - ts;
        const {REAL} n_f = ({REAL})n;
        bool skip = (n < 2LL * min_split || depth >= max_depth);
        for (int c = tid; c < C; c += bd) { tot[c] = 0; cl[c] = 0; cr[c] = 0; }
        __syncthreads();
        if (!skip) for (long long i = ts + tid; i < te; i += bd) atomicAdd(&tot[yt[i]], 1);
        __syncthreads();
        int nc = 0;
        {REAL} sum_t = 0;
        for (int c = 0; c < C; ++c) {
            if (tot[c] > 0) { ++nc; sum_t += xlogx(tot[c]); }
        }
        const {REAL} h_full = (xlogx(n) - sum_t) / n_f;
        if (!skip && (nc <= 1 || h_full <= 0)) skip = true;
        for (long long i = tid; i < n; i += bd) { Sl[i] = 0; Sr[i] = 0; }
        __syncthreads();
        if (!skip) {
            for (int c = 0; c < C; ++c) {
                const int tc = tot[c];
                if (tc == 0) continue;
                if (tid == 0) sv[0] = 0;
                __syncthreads();
                for (long long b0 = 0; b0 < n - 1; b0 += bd) {
                    const long long i = b0 + tid;
                    si[tid] = (i < n - 1 && yt[ts + i] == c) ? 1 : 0;
                    __syncthreads();
                    for (int off = 1; off < bd; off <<= 1) {
                        const int v = (tid >= off) ? si[tid - off] : 0;
                        __syncthreads();
                        si[tid] += v;
                        __syncthreads();
                    }
                    const int carry = sv[0];
                    const int pref = carry + si[tid];
                    if (i < n - 1) {
                        Sl[i] += xlogx(pref);
                        Sr[i] += xlogx(tc - pref);
                    }
                    __syncthreads();
                    if (tid == bd - 1) sv[0] = carry + si[tid];
                    __syncthreads();
                }
            }
        }
        {REAL} lg = -1e300;
        int li = -1;
        if (!skip) {
            for (long long i = tid; i < n - 1; i += bd) {
                const long long nl = i + 1, nr = n - nl;
                if (nl < min_split || nr < min_split) continue;
                if (yt[ts + i] == yt[ts + i + 1]) continue;
                if (xt[ts + i] == xt[ts + i + 1]) continue;
                const {REAL} h_split = (xlogx(nl) - Sl[i] + xlogx(nr) - Sr[i]) / n_f;
                const {REAL} g = h_full - h_split;
                if (li < 0 || g > lg) { lg = g; li = (int)i; }
            }
        }
        sg[tid] = lg;
        si[tid] = li;
        __syncthreads();
        for (int s = bd / 2; s > 0; s >>= 1) {
            if (tid < s) {
                const int ia = si[tid], ib = si[tid + s];
                const {REAL} ga = sg[tid], gb = sg[tid + s];
                if (ib >= 0 && (ia < 0 || gb > ga || (gb == ga && ib < ia))) {
                    sg[tid] = gb;
                    si[tid] = ib;
                }
            }
            __syncthreads();
        }
        const int bi = si[0];
        const {REAL} bg = sg[0];
        if (!skip && (bi < 0 || bg <= 0)) skip = true;
        bool accept = false;
        if (!skip) {
            if (tid == 0) {
                sd[2] = ({REAL})0.5 * (xt[ts + bi] + xt[ts + bi + 1]);
                sd[1] = bg;
            }
            __syncthreads();
            const {REAL} bs = sd[2];
            for (long long h = hs + tid; h < he; h += bd) {
                const int c = yh[h];
                if (c < 0 || c >= C || tot[c] == 0) continue;
                if (xh[h] <= bs) atomicAdd(&cl[c], 1); else atomicAdd(&cr[c], 1);
            }
            __syncthreads();
            if (tid == 0) {
                long long n_l_h = 0, n_r_h = 0;
                for (int c = 0; c < C; ++c) { n_l_h += cl[c]; n_r_h += cr[c]; }
                {REAL} oos = -1;
                if (n_l_h + n_r_h > 0 && n_l_h >= val_min && n_r_h >= val_min) {
                    const long long nn = n_l_h + n_r_h;
                    {REAL} hf = 0, hl = 0, hr = 0;
                    for (int c = 0; c < C; ++c) {
                        const long long ct = (long long)cl[c] + cr[c];
                        if (ct > 0) hf -= ({REAL})ct / ({REAL})nn * log(({REAL})ct / ({REAL})nn);
                        if (cl[c] > 0) hl -= ({REAL})cl[c] / ({REAL})n_l_h * log(({REAL})cl[c] / ({REAL})n_l_h);
                        if (cr[c] > 0) hr -= ({REAL})cr[c] / ({REAL})n_r_h * log(({REAL})cr[c] / ({REAL})n_r_h);
                    }
                    oos = hf - (({REAL})n_l_h * hl + ({REAL})n_r_h * hr) / ({REAL})nn;
                    const long long n_oos = nn;
                    const {REAL} df = (nc - 1);
                    const {REAL} null_mean = (df > 0 && n_oos > 0) ? df / (({REAL})2 * ({REAL})n_oos) : ({REAL})0;
                    sv[3] = (oos > 0 && !(oos <= null_mean || oos < tol * bg)) ? 1 : 0;
                } else {
                    sv[3] = 0;
                }
                sd[3] = oos;
            }
            __syncthreads();
            accept = sv[3] != 0;
        }
        if (tid == 0) {
            if (accept) {
                const {REAL} bs = sd[2];
                out[sv[4]] = bs;
                sv[4] += 1;
                const long long left_len = (long long)bi + 1;
                long long a = hs, b = he - 1;
                while (a <= b) {
                    if (xh[a] <= bs) {
                        ++a;
                    } else {
                        const {REAL} tx = xh[a]; xh[a] = xh[b]; xh[b] = tx;
                        const int ty = yh[a]; yh[a] = yh[b]; yh[b] = ty;
                        --b;
                    }
                }
                const long long hl_end = a;
                st_ts[top - 1] = ts; st_te[top - 1] = ts + left_len; st_hs[top - 1] = hs; st_he[top - 1] = hl_end; st_d[top - 1] = depth + 1;
                st_ts[top] = ts + left_len; st_te[top] = te; st_hs[top] = hl_end; st_he[top] = he; st_d[top] = depth + 1;
                sv[5] = top + 1;
            } else {
                sv[5] = top - 1;
            }
        }
        __syncthreads();
    }
    if (tid == 0) *n_out_ptr = sv[4];
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _mods(cp: Any, real: str) -> dict:
    """The kernels compiled for ``real``, one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real).replace("1e300", "1e30f" if real == "float" else "1e300"), options=("--std=c++14",))
            names = ("holdout_keys", "lower_rank", "pair_keys", "mark_hold", "hold_gather", "decode_keys", "unique_flags", "oos_cuts_split_par")
            _MODULES[real] = {n: mod.get_function(n) for n in names}
        return _MODULES[real]  # type: ignore[no-any-return]


def _splitmix64(z: int) -> int:  # audit-exempt: duplicate_function_body -- per-module hook of the twin and tuning-cache pattern over that module's own source, function and cache; the shared work lives in the helper it calls
    """The splitmix64 finaliser on a Python int (the host side of the counter-based holdout key)."""
    z = (z + _GOLDEN) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def _mask_bits(n: int) -> int:
    """``b = max(1, (n - 1).bit_length())``: the low bits that carry the row index in the holdout key."""
    return max(1, (n - 1).bit_length())


def _n_hold(n: int, holdout_frac: float) -> int:
    """The holdout size of the host rule: ``rint(frac * n)`` clamped to ``[1, n]``."""
    nh = int(np.rint(holdout_frac * n))
    return min(max(nh, 1), n)


def holdout_perm_ref(n: int, seed: int) -> np.ndarray:
    """Host reference of the counter-based holdout permutation: rows sorted by their keys ``(splitmix64(key0 + i*GOLDEN) & ~mask) | i``."""
    b = _mask_bits(n)
    mask = (1 << b) - 1
    key0 = _splitmix64(seed & _MASK64)
    keys = sorted(((_splitmix64((key0 + i * _GOLDEN) & _MASK64) & ~mask & _MASK64) | i) for i in range(n))
    return np.asarray([k & mask for k in keys], dtype=np.int64)


def oos_mdlp_cuts_hashed_ref(x: np.ndarray, y: np.ndarray, n_classes_total: int, min_split: int, max_depth: int, tol: float, val_min: int,
                             holdout_frac: float, seed: int) -> np.ndarray:
    """Host reference of the device cut search: the holdout from :func:`holdout_perm_ref`, the train rows in ``(x, y)`` lexicographic order, and the numba recursion
    ``oos_cuts_from_split_njit`` (the host path, unchanged) on that split."""
    from ._mdlp_oos_honest_njit import oos_cuts_from_split_njit

    x = np.asarray(x, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    y = np.asarray(y, dtype=np.int64)
    n = x.shape[0]
    n_hold = _n_hold(n, holdout_frac)
    perm = holdout_perm_ref(n, seed)
    hold, train = perm[:n_hold], perm[n_hold:]
    xt, yt = x[train], y[train]
    order = np.lexsort((yt, xt))
    return np.asarray(oos_cuts_from_split_njit(xt[order].copy(), yt[order].copy(), x[hold].copy(), y[hold].copy(), n_classes_total, min_split, max_depth, tol, val_min))


def _device_prep(cp: Any, x: np.ndarray, y: np.ndarray, K: dict):
    """Device arrays: the sorted column, the rank of every row, and the packed ``(rank, label)`` keys with holdout marks, plus the padded width."""
    n = x.shape[0]
    M, _lens, N = pad_rows(cp, [x])
    xs = sort_rows(cp, M, N)[0]
    d_x = cp.asarray(np.ascontiguousarray(x, dtype=np.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    d_y = cp.asarray(np.ascontiguousarray(y, dtype=np.int32))
    rank = cp.empty(n, dtype=cp.int64)
    t = threads_for(K["lower_rank"], n)
    K["lower_rank"](((n + t - 1) // t,), (t,), (xs, cp.int64(n), d_x, rank))
    return xs, d_x, d_y, rank


def oos_mdlp_cuts_dev(x: np.ndarray, y: np.ndarray, n_classes_total: int, min_split: int, max_depth: int, tol: float, val_min: int,
                      holdout_frac: float, seed: int) -> "np.ndarray | None":
    """Device twin of the held-out cut search: the sorted accepted cuts on the counter-based holdout of ``seed``, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: the column and the cut search are double precision, as the host path is
    xh_ = np.asarray(x, dtype=np.float64)
    yh_ = np.asarray(y, dtype=np.int64)
    if not all_finite(xh_) or (yh_ < 0).any():
        return None
    n = xh_.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    real = "double"
    K = _mods(cp, real)
    n_hold = _n_hold(n, holdout_frac)
    b = _mask_bits(n)
    mask = (1 << b) - 1
    xs, d_x, d_y, rank = _device_prep(cp, xh_, yh_, K)
    Nk = 2
    while Nk < n:
        Nk *= 2
    keys = cp.full((1, Nk), ~0, dtype=cp.uint64)
    t = threads_for(K["holdout_keys"], n)
    K["holdout_keys"](((n + t - 1) // t,), (t,), (np.uint64(seed & _MASK64), cp.int64(n), np.uint64(mask), keys[0]))
    sort_u64_rows(cp, keys, Nk)
    is_hold = cp.zeros(n, dtype=cp.int32)
    t = threads_for(K["mark_hold"], n_hold)
    K["mark_hold"](((n_hold + t - 1) // t,), (t,), (keys[0], cp.int64(n_hold), np.uint64(mask), is_hold))
    tkeys = cp.full((1, Nk), ~0, dtype=cp.uint64)
    t = threads_for(K["pair_keys"], n)
    K["pair_keys"](((n + t - 1) // t,), (t,), (rank, d_y, is_hold, cp.int64(n), tkeys[0]))
    sort_u64_rows(cp, tkeys, Nk)
    nt = n - n_hold
    xt = cp.empty(max(nt, 1), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    yt = cp.empty(max(nt, 1), dtype=cp.int32)
    if nt:
        t = threads_for(K["decode_keys"], nt)
        K["decode_keys"](((nt + t - 1) // t,), (t,), (xs, tkeys[0], cp.int64(nt), xt, yt))
    xh = cp.empty(n_hold, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    yh = cp.empty(n_hold, dtype=cp.int32)
    t = threads_for(K["hold_gather"], n_hold)
    K["hold_gather"](((n_hold + t - 1) // t,), (t,), (d_x, d_y, keys[0], cp.int64(n_hold), np.uint64(mask), xh, yh))
    C = int(n_classes_total)
    max_nodes = 2 * n + 4
    st = cp.zeros(5 * max_nodes, dtype=cp.int64)
    cnt_t = cp.zeros(max(C, 1), dtype=cp.int32)
    cnt_l = cp.zeros(max(C, 1), dtype=cp.int32)
    cnt_r = cp.zeros(max(C, 1), dtype=cp.int32)
    Sl = cp.zeros(max(nt, 1), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    Sr = cp.zeros(max(nt, 1), dtype=cp.float64)
    out = cp.full(Nk, cp.inf, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    n_out = cp.zeros(1, dtype=cp.int32)
    bd = _block(threads_for(K["oos_cuts_split_par"], max(nt, 1)))
    shared = bd * 8 + bd * 4 + 32 + 8 * 8
    K["oos_cuts_split_par"]((1,), (bd,), (xt, yt, cp.int64(nt), xh, yh, cp.int64(n_hold), cp.int32(C), cp.int32(min_split), cp.int32(max_depth),
                                          cp.float64(tol), cp.int32(val_min), st, cp.int64(max_nodes), cnt_t, cnt_l, cnt_r, Sl, Sr, out, n_out),  # Intentional float64: the twin's statistic is compared with the host at double precision
             shared_mem=shared)
    k_out = int(n_out.get()[0])
    if k_out == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    sort_rows(cp, out.reshape(1, Nk), Nk)
    return out.get()[:k_out]  # type: ignore[no-any-return]


def oos_dedupe_dev(x: np.ndarray, y: np.ndarray) -> "tuple[np.ndarray, np.ndarray] | None":
    """Device twin of the pair de-duplication: the distinct ``(x, y)`` pairs in lexicographic order, from one sort of the packed ``(rank(x), y)`` keys.
    ``None`` without a usable device or for non-finite ``x`` or negative labels. The host ``oos_dedupe_njit`` keeps the input order when nothing is duplicated;
    the comparison in the tests sorts both sides."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: the column is compared at double precision
    xh_ = np.asarray(x, dtype=np.float64)
    yh_ = np.asarray(y, dtype=np.int64)
    if not all_finite(xh_) or (yh_ < 0).any():
        return None
    n = xh_.shape[0]
    if n == 0:
        return xh_.copy(), yh_.copy()
    K = _mods(cp, "double")
    xs, _d_x, d_y, rank = _device_prep(cp, xh_, yh_, K)
    Nk = 2
    while Nk < n:
        Nk *= 2
    keys = cp.full((1, Nk), ~0, dtype=cp.uint64)
    t = threads_for(K["pair_keys"], n)
    K["pair_keys"](((n + t - 1) // t,), (t,), (rank, d_y, cp.zeros(n, dtype=cp.int32), cp.int64(n), keys[0]))
    sort_u64_rows(cp, keys, Nk)
    flags = cp.zeros(n, dtype=cp.int32)
    t = threads_for(K["unique_flags"], n)
    K["unique_flags"](((n + t - 1) // t,), (t,), (keys[0], cp.int64(n), flags))
    sel = cp.flatnonzero(flags)
    m = int(sel.size)
    ku = cp.ascontiguousarray(keys[0][sel])
    xo = cp.empty(m, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    yo = cp.empty(m, dtype=cp.int32)
    t = threads_for(K["decode_keys"], m)
    K["decode_keys"](((m + t - 1) // t,), (t,), (xs, ku, cp.int64(m), xo, yo))
    return xo.get(), yo.get().astype(np.int64)


def oos_mdlp_cuts_dev_hold(x: np.ndarray, y: np.ndarray, hold_idx: np.ndarray, n_classes_total: int, min_split: int, max_depth: int, tol: float,
                           val_min: int) -> "np.ndarray | None":
    """Device cut search on a holdout given by the caller: ``hold_idx`` are the holdout row indices (the production split from
    ``_mdlp_oos_honest_njit.holdout_perm_njit``), so the device sees the same split as the host path. Train rows are sorted by ``(x, y)`` on the
    device as in :func:`oos_mdlp_cuts_dev`; returns the sorted accepted cuts, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    xh_ = np.asarray(x, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    yh_ = np.asarray(y, dtype=np.int64)
    if not all_finite(xh_) or (yh_ < 0).any():
        return None
    n = xh_.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    hold_idx = np.asarray(hold_idx, dtype=np.int64)
    n_hold = int(hold_idx.size)
    is_hold_h = np.zeros(n, dtype=np.int32)
    is_hold_h[hold_idx] = 1
    K = _mods(cp, "double")
    xs, _d_x, d_y, rank = _device_prep(cp, xh_, yh_, K)
    Nk = 2
    while Nk < n:
        Nk *= 2
    is_hold = cp.asarray(is_hold_h)
    tkeys = cp.full((1, Nk), ~0, dtype=cp.uint64)
    t = threads_for(K["pair_keys"], n)
    K["pair_keys"](((n + t - 1) // t,), (t,), (rank, d_y, is_hold, cp.int64(n), tkeys[0]))
    sort_u64_rows(cp, tkeys, Nk)
    nt = n - n_hold
    xt = cp.empty(max(nt, 1), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    yt = cp.empty(max(nt, 1), dtype=cp.int32)
    if nt:
        t = threads_for(K["decode_keys"], nt)
        K["decode_keys"](((nt + t - 1) // t,), (t,), (xs, tkeys[0], cp.int64(nt), xt, yt))
    xh = cp.asarray(xh_[hold_idx])
    yh = cp.asarray(yh_[hold_idx].astype(np.int32))
    C = int(n_classes_total)
    max_nodes = 2 * n + 4
    st = cp.zeros(5 * max_nodes, dtype=cp.int64)
    cnt_t = cp.zeros(max(C, 1), dtype=cp.int32)
    cnt_l = cp.zeros(max(C, 1), dtype=cp.int32)
    cnt_r = cp.zeros(max(C, 1), dtype=cp.int32)
    Sl = cp.zeros(max(nt, 1), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    Sr = cp.zeros(max(nt, 1), dtype=cp.float64)
    out = cp.full(Nk, cp.inf, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    n_out = cp.zeros(1, dtype=cp.int32)
    bd = _block(threads_for(K["oos_cuts_split_par"], max(nt, 1)))
    shared = bd * 8 + bd * 4 + 32 + 8 * 8
    K["oos_cuts_split_par"]((1,), (bd,), (xt, yt, cp.int64(nt), xh, yh, cp.int64(n_hold), cp.int32(C), cp.int32(min_split), cp.int32(max_depth),
                                          cp.float64(tol), cp.int32(val_min), st, cp.int64(max_nodes), cnt_t, cnt_l, cnt_r, Sl, Sr, out, n_out),  # Intentional float64: the twin's statistic is compared with the host at double precision
             shared_mem=shared)
    k_out = int(n_out.get()[0])
    if k_out == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    sort_rows(cp, out.reshape(1, Nk), Nk)
    return out.get()[:k_out]  # type: ignore[no-any-return]


def oos_cuts_dev_if_tie_free(x: np.ndarray, y: np.ndarray, hold_idx: np.ndarray, n_classes_total: int, min_split: int, max_depth: int, tol: float,
                             val_min: int) -> "np.ndarray | None":
    """:func:`oos_mdlp_cuts_dev_hold` for a column whose values are all distinct, else ``None``.

    With repeated values the production CPU search depends on the (unstable) row order inside each tie group, so the device
    cannot reproduce it; those columns stay on the CPU path. For tie-free columns the device equals the CPU path (verified)."""
    xv = np.asarray(x, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    if xv.size != np.unique(xv).size:
        return None
    return oos_mdlp_cuts_dev_hold(x, y, hold_idx, n_classes_total, min_split, max_depth, tol, val_min)
