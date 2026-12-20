"""Exact per-column order statistics on the device by radix select, for the quantile edges of ``quantile_order_stats_device``.

The quantile edges read two order statistics per quantile (numpy's linear interpolation) and whether a column has more than ``low_card_cap`` distinct values. The sort path radix-sorted every
column (a 64-bit ``column | value | row`` key per cell, 1e9 keys at 100000 x 10000: 3.1 s of thrust sorts that hold the GIL) to read them. Here one block per column finds the wanted ranks without
sorting: the float32 values map to order-preserving 32-bit keys, a histogram of the top 11 key bits places each wanted rank in a bucket, and three more passes (8, 8 and 5 bits) histogram only the
elements whose key shares a wanted rank's resolved prefix, so after four passes every wanted rank's key, hence its value, is exact. The first pass also marks the top 16 key bits of every value in
a 65536-bit map: its set bits are a lower bound on the distinct values, and a column the map cannot place above ``low_card_cap`` is counted exactly (up to ``low_card_cap + 1``) in a shared hash set.

So the values at the wanted ranks are the sorted column's (bit for bit, -0.0 read as 0.0 as the sort path does), and ``distinct`` is exact up to ``low_card_cap`` (a lower bound above it): every
decision the callers make from it (more than ``low_card_cap`` distinct values or not) is the sort path's.

nvprof, 300 columns x 100000 rows, 18 bins (GTX 1050 Ti): 15.2 ms (the sort path 65 ms a 100 columns with the upload); occupancy 0.50 (36.6 KB of shared memory a block), load efficiency
100 percent, DRAM 36.6 GB/s, stalls 36 percent data request and 37 percent execution dependency (the binary search of the wanted prefixes).

The second kernel (:data:`_SRC_V2`, the one launched) splits the key 11 + 7 + 7 + 7: its 128-bin slot histograms hold 32 or 64 wanted prefixes a pass, so up to that many ranks every level reads the column
once (the first held 32 prefixes of 256 bins and re-read the column for every further 32). It reads the column through float4 loads, finds a level-2 slot in a 2048-entry table instead of a binary
search, and skips the distinct map when no count is asked for. nvprof, 204 columns x 100000 rows, 9 ranks: 4.6 against 8.1 ms, occupancy 0.74, DRAM 70 GB/s, the same keys and counts.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Optional

import numpy as np

#: wanted ranks a launch resolves (two per quantile: 2 * (n_bins + 1)); more go to the sort path
MAX_RANKS = 256
#: low-card caps the exact distinct count holds (the shared hash set has 256 slots and stays at most half full)
MAX_LOW_CARD_CAP = 127
#: device bytes a cell of a block takes beside the float32 values: the finite mask, the codes and their transpose of the fused path, a column subset copy
SELECT_BYTES_PER_CELL = 16

_SRC = r"""
#define NT 512
#define MAXR 256
#define MAXS 32
#define HCAP 256
__device__ __forceinline__ unsigned int fkey(const float v) {
    const unsigned int u = __float_as_uint(v + 0.0f);  // + 0.0 reads -0.0 as 0.0
    return u ^ ((u >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}
__device__ __forceinline__ int block_sum(int v, int* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    int t = 0;
    if (threadIdx.x == 0) { for (int i = 0; i < NT / 32; ++i) t += red[i]; red[0] = t; }
    __syncthreads();
    t = red[0];
    __syncthreads();
    return t;
}
extern "C" __global__ void __launch_bounds__(NT) quantile_select(const float* __restrict__ x, const long long n, const int* __restrict__ ranks, const int R,
                                                                 unsigned int* __restrict__ out_keys, int* __restrict__ distinct_lb, const int low_cap) {
    __shared__ int sh[MAXS * 256];        // level 1: the 2048-bin histogram of the top 11 key bits and the 65536-bit map of the top 16; levels 2 to 4: MAXS slot histograms
    __shared__ unsigned int pref[MAXR];   // the key bits of each wanted rank resolved so far
    __shared__ int resid[MAXR];           // its rank among the elements that share those bits
    __shared__ unsigned int uniq[MAXR];   // the distinct prefixes of the wanted ranks at a level (ranks ascend, so they do)
    __shared__ short slot_of[MAXR];
    __shared__ int n_uniq;
    __shared__ int red[NT / 32];
    __shared__ int wsum[NT / 32];
    __shared__ unsigned int hset[HCAP];
    __shared__ int hcount;
    const int col = blockIdx.x, tid = threadIdx.x;
    const float* xc = x + (long long)col * n;
    int* hist1 = sh;
    unsigned int* bm = (unsigned int*)(sh + 2048);
    for (int i = tid; i < 4096; i += NT) sh[i] = 0;
    __syncthreads();
    for (long long r = tid; r < n; r += NT) {
        const unsigned int k = fkey(xc[r]);
        atomicAdd(&hist1[k >> 21], 1);
        atomicOr(&bm[k >> 21], 1u << ((k >> 16) & 31u));
    }
    __syncthreads();
    int c = 0;
    for (int i = tid; i < 2048; i += NT) c += __popc(bm[i]);
    c = block_sum(c, red);
    if (c <= low_cap && low_cap < HCAP / 2) {
        // the map cannot tell more than low_cap distinct values apart: count them exactly (stopping at low_cap + 1) in a shared open-addressing set; finite keys stay below the empty mark
        for (int i = tid; i < HCAP; i += NT) hset[i] = 0xFFFFFFFFu;
        if (tid == 0) hcount = 0;
        __syncthreads();
        for (long long r = tid; r < n; r += NT) {
            if (*(volatile int*)&hcount > low_cap) break;
            const unsigned int k = fkey(xc[r]);
            unsigned int h = (k * 2654435761u) & (HCAP - 1);
            for (int probe = 0; probe < HCAP; ++probe) {  // a full set already holds more than low_cap keys
                const unsigned int old = atomicCAS(&hset[h], 0xFFFFFFFFu, k);
                if (old == 0xFFFFFFFFu) { atomicAdd(&hcount, 1); break; }
                if (old == k) break;
                h = (h + 1) & (HCAP - 1);
            }
        }
        __syncthreads();
        c = hcount;  // exact up to low_cap, else above it
        __syncthreads();
    }
    if (tid == 0) distinct_lb[col] = c;
    // exclusive prefix of the 2048 bins in place: thread tid owns bins 4 tid .. 4 tid + 3
    int v0 = hist1[4 * tid], v1 = hist1[4 * tid + 1], v2 = hist1[4 * tid + 2], v3 = hist1[4 * tid + 3];
    int s = v0 + v1 + v2 + v3;
    const int lane = tid & 31, warp = tid >> 5;
    int incl = s;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
    if (lane == 31) wsum[warp] = incl;
    __syncthreads();
    if (tid == 0) { int a = 0; for (int i = 0; i < NT / 32; ++i) { const int t = wsum[i]; wsum[i] = a; a += t; } }
    __syncthreads();
    const int ex = incl - s + wsum[warp];
    hist1[4 * tid] = ex; hist1[4 * tid + 1] = ex + v0; hist1[4 * tid + 2] = ex + v0 + v1; hist1[4 * tid + 3] = ex + v0 + v1 + v2;
    __syncthreads();
    for (int t = tid; t < R; t += NT) {
        const int rk = ranks[t];
        int lo = 0, hi = 2047;  // the last bin whose exclusive prefix is at most the rank (it holds the rank's element)
        while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (hist1[mid] <= rk) lo = mid; else hi = mid - 1; }
        pref[t] = (unsigned int)lo;
        resid[t] = rk - hist1[lo];
    }
    const int SB[3] = {21, 13, 5};
    const int WB[3] = {8, 8, 5};
    for (int L = 0; L < 3; ++L) {
        const int sb = SB[L], w = WB[L], sd = sb - w, nbin = 1 << w;
        __syncthreads();
        if (tid == 0) {
            int u = 0;
            for (int t = 0; t < R; ++t) { if (t == 0 || pref[t] != pref[t - 1]) uniq[u++] = pref[t]; slot_of[t] = (short)(u - 1); }
            n_uniq = u;
        }
        __syncthreads();
        const int U = n_uniq;
        for (int s0 = 0; s0 < U; s0 += MAXS) {
            const int s1 = min(U, s0 + MAXS);
            for (int i = tid; i < (s1 - s0) * nbin; i += NT) sh[i] = 0;
            __syncthreads();
            for (long long r = tid; r < n; r += NT) {
                const unsigned int k = fkey(xc[r]);
                const unsigned int p = k >> sb;
                int lo = s0, hi = s1;
                while (lo < hi) { const int mid = (lo + hi) >> 1; if (uniq[mid] < p) lo = mid + 1; else hi = mid; }
                if (lo < s1 && uniq[lo] == p) atomicAdd(&sh[(lo - s0) * nbin + ((k >> sd) & (unsigned int)(nbin - 1))], 1);
            }
            __syncthreads();
            for (int t = tid; t < R; t += NT) {
                const int sl = slot_of[t];
                if (sl >= s0 && sl < s1) {
                    const int* hh = sh + (sl - s0) * nbin;
                    int acc = 0, d = 0;
                    const int rr = resid[t];
                    for (; d < nbin - 1; ++d) { const int cnt = hh[d]; if (acc + cnt > rr) break; acc += cnt; }
                    pref[t] = (pref[t] << w) | (unsigned int)d;
                    resid[t] = rr - acc;
                }
            }
            __syncthreads();  // the next slot group zeroes the histograms these reads use
        }
    }
    __syncthreads();
    for (int t = tid; t < R; t += NT) out_keys[(long long)col * R + t] = pref[t];
}
"""

#: the second select kernel (``SHN`` the ints of its shared histograms): float4 loads, an 11 + 7 + 7 + 7 bit split whose 128-bin slot histograms hold 32 (16 KB) or 64 (32 KB) wanted prefixes a pass
#: (the first held 32 of 256 bins, and its last level 32 of 32 bins, at 36.6 KB), a slot table instead of the binary search at level 2, and no distinct map when no count is asked for. 204 columns x
#: 100000 rows, the same keys and counts: 9 ranks 8.27 against 4.87 ms, 42 ranks 13.24 against 6.67, 254 ranks 33.58 against 15.49 (GTX 1050 Ti).
_SRC_V2 = r"""
#define NT 512
#define MAXR 256
#define HCAP 256
__device__ __forceinline__ unsigned int fkey(const float v) {
    const unsigned int u = __float_as_uint(v + 0.0f);
    return u ^ ((u >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}
__device__ __forceinline__ int block_sum(int v, int* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    int t = 0;
    if (threadIdx.x == 0) { for (int i = 0; i < NT / 32; ++i) t += red[i]; red[0] = t; }
    __syncthreads();
    t = red[0];
    __syncthreads();
    return t;
}
// every key of the column, four at a time through float4 loads when the column starts 16-byte aligned (the order of the keys does not matter to a histogram)
#define FOR_KEYS(...)                                                                                    \
    if (vec) {                                                                                            \
        const float4* x4 = (const float4*)xc;                                                             \
        const long long n4 = n >> 2;                                                                      \
        for (long long r = tid; r < n4; r += NT) {                                                        \
            const float4 q = x4[r];                                                                       \
            { const unsigned int k = fkey(q.x); __VA_ARGS__ }                                                    \
            { const unsigned int k = fkey(q.y); __VA_ARGS__ }                                                    \
            { const unsigned int k = fkey(q.z); __VA_ARGS__ }                                                    \
            { const unsigned int k = fkey(q.w); __VA_ARGS__ }                                                    \
        }                                                                                                 \
        for (long long r = (n4 << 2) + tid; r < n; r += NT) { const unsigned int k = fkey(xc[r]); __VA_ARGS__ }  \
    } else {                                                                                              \
        for (long long r = tid; r < n; r += NT) { const unsigned int k = fkey(xc[r]); __VA_ARGS__ }              \
    }
extern "C" __global__ void __launch_bounds__(NT) quantile_select_v2(const float* __restrict__ x, const long long n, const int* __restrict__ ranks, const int R,
                                                                    unsigned int* __restrict__ out_keys, int* __restrict__ distinct_lb, const int low_cap) {
    __shared__ int sh[SHN];              // level 1: the 2048-bin histogram and (a distinct count asked for) the 65536-bit map; levels 2 to 4: SHN / 128 slot histograms
    __shared__ unsigned int pref[MAXR];
    __shared__ int resid[MAXR];
    __shared__ unsigned int uniq[MAXR];
    __shared__ short slot_of[MAXR];
    __shared__ short lut[2048];          // level 2: the slot of every 11-bit prefix (-1 for none), read once a key instead of a binary search
    __shared__ int n_uniq;
    __shared__ int red[NT / 32];
    __shared__ int wsum[NT / 32];
    __shared__ unsigned int hset[HCAP];
    __shared__ int hcount;
    const int col = blockIdx.x, tid = threadIdx.x;
    const float* xc = x + (long long)col * n;
    const bool vec = ((((unsigned long long)xc) & 15ull) == 0ull);
    int* hist1 = sh;
    unsigned int* bm = (unsigned int*)(sh + 2048);
    const bool want = low_cap >= 0;  // a negative cap: no distinct count (the map and its atomics are skipped, distinct_lb holds 0)
    for (int i = tid; i < (want ? 4096 : 2048); i += NT) sh[i] = 0;
    __syncthreads();
    if (want) {
        FOR_KEYS(atomicAdd(&hist1[k >> 21], 1); atomicOr(&bm[k >> 21], 1u << ((k >> 16) & 31u));)
    } else {
        FOR_KEYS(atomicAdd(&hist1[k >> 21], 1);)
    }
    __syncthreads();
    int c = 0;
    if (want) {
        for (int i = tid; i < 2048; i += NT) c += __popc(bm[i]);
        c = block_sum(c, red);
        if (c <= low_cap && low_cap < HCAP / 2) {
            for (int i = tid; i < HCAP; i += NT) hset[i] = 0xFFFFFFFFu;
            if (tid == 0) hcount = 0;
            __syncthreads();
            for (long long r = tid; r < n; r += NT) {
                if (*(volatile int*)&hcount > low_cap) break;
                const unsigned int k = fkey(xc[r]);
                unsigned int h = (k * 2654435761u) & (HCAP - 1);
                for (int probe = 0; probe < HCAP; ++probe) {
                    const unsigned int old = atomicCAS(&hset[h], 0xFFFFFFFFu, k);
                    if (old == 0xFFFFFFFFu) { atomicAdd(&hcount, 1); break; }
                    if (old == k) break;
                    h = (h + 1) & (HCAP - 1);
                }
            }
            __syncthreads();
            c = hcount;
            __syncthreads();
        }
    }
    if (tid == 0) distinct_lb[col] = c;
    int v0 = hist1[4 * tid], v1 = hist1[4 * tid + 1], v2 = hist1[4 * tid + 2], v3 = hist1[4 * tid + 3];
    int s = v0 + v1 + v2 + v3;
    const int lane = tid & 31, warp = tid >> 5;
    int incl = s;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
    if (lane == 31) wsum[warp] = incl;
    __syncthreads();
    if (tid == 0) { int a = 0; for (int i = 0; i < NT / 32; ++i) { const int t = wsum[i]; wsum[i] = a; a += t; } }
    __syncthreads();
    const int ex = incl - s + wsum[warp];
    hist1[4 * tid] = ex; hist1[4 * tid + 1] = ex + v0; hist1[4 * tid + 2] = ex + v0 + v1; hist1[4 * tid + 3] = ex + v0 + v1 + v2;
    __syncthreads();
    for (int t = tid; t < R; t += NT) {
        const int rk = ranks[t];
        int lo = 0, hi = 2047;
        while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (hist1[mid] <= rk) lo = mid; else hi = mid - 1; }
        pref[t] = (unsigned int)lo;
        resid[t] = rk - hist1[lo];
    }
    // 11 + 7 + 7 + 7 key bits: 128-bin slot histograms, SHN / 128 of them a pass. The shifts are arithmetic in L: the arrays {21, 14, 7} and {7, 7, 7} they replace
    // sat on the stack and spilled 16 bytes on sm_120 at SHN 4096
    for (int L = 0; L < 3; ++L) {
        const int sb = 21 - 7 * L, w = 7, sd = sb - w, nbin = 1 << w;
        __syncthreads();
        if (tid == 0) {
            int u = 0;
            for (int t = 0; t < R; ++t) { if (t == 0 || pref[t] != pref[t - 1]) uniq[u++] = pref[t]; slot_of[t] = (short)(u - 1); }
            n_uniq = u;
        }
        __syncthreads();
        const int U = n_uniq;
        if (L == 0) {
            for (int i = tid; i < 2048; i += NT) lut[i] = -1;
            __syncthreads();
            for (int u = tid; u < U; u += NT) lut[uniq[u]] = (short)u;
            __syncthreads();
        }
        const int G = SHN / nbin;  // slot histograms one pass holds
        for (int s0 = 0; s0 < U; s0 += G) {
            const int s1 = min(U, s0 + G);
            for (int i = tid; i < (s1 - s0) * nbin; i += NT) sh[i] = 0;
            __syncthreads();
            if (L == 0) {
                FOR_KEYS(const int sl = lut[k >> 21]; if (sl >= s0 && sl < s1) atomicAdd(&sh[(sl - s0) * nbin + ((k >> sd) & (unsigned int)(nbin - 1))], 1);)
            } else {
                FOR_KEYS(const unsigned int p = k >> sb; int lo = s0, hi = s1;
                         while (lo < hi) { const int mid = (lo + hi) >> 1; if (uniq[mid] < p) lo = mid + 1; else hi = mid; }
                         if (lo < s1 && uniq[lo] == p) atomicAdd(&sh[(lo - s0) * nbin + ((k >> sd) & (unsigned int)(nbin - 1))], 1);)
            }
            __syncthreads();
            for (int t = tid; t < R; t += NT) {
                const int sl = slot_of[t];
                if (sl >= s0 && sl < s1) {
                    const int* hh = sh + (sl - s0) * nbin;
                    int acc = 0, d = 0;
                    const int rr = resid[t];
                    for (; d < nbin - 1; ++d) { const int cnt = hh[d]; if (acc + cnt > rr) break; acc += cnt; }
                    pref[t] = (pref[t] << w) | (unsigned int)d;
                    resid[t] = rr - acc;
                }
            }
            __syncthreads();
        }
    }
    __syncthreads();
    for (int t = tid; t < R; t += NT) out_keys[(long long)col * R + t] = pref[t];
}
"""

_KERNEL_V2: dict = {}
#: wanted ranks up to which the 16 KB build (more blocks a multiprocessor) beats the 32 KB one (one pass a level either way)
V2_NARROW_MAX_RANKS = 32


def _v3_source(src: str) -> str:
    """:data:`_SRC_V2` that also flags a column holding a NaN or an infinity: its distinct count reads -1. Under the order-preserving key map a value is non-finite exactly
    when its key is at least ``fkey(+inf) = 0xFF800000`` or at most ``fkey(-inf) = 0x007FFFFF``, so the first pass answers it with two compares a key, and the caller drops
    the separate ``isfinite(...).all()`` pass over the block and its wait (1.7 ms of a 167-column block of 100000 rows on a GTX 1050 Ti)."""
    edits = [
        ("quantile_select_v2(", "quantile_select_v3("),
        ("    const bool want = low_cap >= 0;", "    int bad = 0;\n    const bool want = low_cap >= 0;"),
        ("FOR_KEYS(atomicAdd(&hist1[k >> 21], 1); atomicOr(&bm[k >> 21], 1u << ((k >> 16) & 31u));)",
         "FOR_KEYS(atomicAdd(&hist1[k >> 21], 1); atomicOr(&bm[k >> 21], 1u << ((k >> 16) & 31u)); bad |= (k >= 0xFF800000u) | (k <= 0x007FFFFFu);)"),
        ("FOR_KEYS(atomicAdd(&hist1[k >> 21], 1);)", "FOR_KEYS(atomicAdd(&hist1[k >> 21], 1); bad |= (k >= 0xFF800000u) | (k <= 0x007FFFFFu);)"),
        ("    if (tid == 0) distinct_lb[col] = c;", "    const int nonfinite = block_sum(bad, red);\n    if (tid == 0) distinct_lb[col] = nonfinite ? -1 : c;"),
    ]
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(f"the v3 edit no longer matches the v2 kernel source: {old!r}")
        src = src.replace(old, new)
    return src


_SRC_V3 = _v3_source(_SRC_V2)
_KERNEL_V3: dict = {}

_KERNEL: dict = {}
_LOCK = threading.Lock()


def select_enabled() -> bool:
    """Whether the quantile edges take the radix select (``MLFRAME_QUANTILE_SELECT=0`` keeps the sort path)."""
    return os.environ.get("MLFRAME_QUANTILE_SELECT", "1").strip().lower() not in ("0", "false", "off", "no")


def select_applies(n: int, n_ranks: int, low_card_cap: int) -> bool:
    """Whether one launch answers ``n_ranks`` wanted ranks of ``n``-row columns with an exact distinct count up to ``low_card_cap``."""
    return select_enabled() and 1 <= int(n) < 2**31 and 1 <= int(n_ranks) <= MAX_RANKS and 0 <= int(low_card_cap) <= MAX_LOW_CARD_CAP


def _kernel_v1(cp: Any) -> Any:
    """The first compiled select kernel, once per process; :func:`_kernel_v2` replaced it, kept as the reference."""
    with _LOCK:
        kern = _KERNEL.get("k")
        if kern is None:
            kern = _KERNEL["k"] = cp.RawModule(code=_SRC, options=("--std=c++14",)).get_function("quantile_select")
    return kern


def _kernel_v2(cp: Any, n_ranks: int) -> Any:
    """The compiled second select kernel for ``n_ranks`` wanted ranks (the 16 KB build up to :data:`V2_NARROW_MAX_RANKS`, else the 32 KB one), each once per process."""
    shn = 4096 if int(n_ranks) <= V2_NARROW_MAX_RANKS else 8192
    with _LOCK:
        kern = _KERNEL_V2.get(shn)
        if kern is None:
            kern = _KERNEL_V2[shn] = cp.RawModule(code=_SRC_V2.replace("SHN", str(shn)), options=("--std=c++14",)).get_function("quantile_select_v2")
    return kern


def _kernel_v3(cp: Any, n_ranks: int) -> Any:
    """The compiled :data:`_SRC_V3` select kernel (non-finite columns flagged) for ``n_ranks`` wanted ranks, each build once per process."""
    shn = 4096 if int(n_ranks) <= V2_NARROW_MAX_RANKS else 8192
    with _LOCK:
        kern = _KERNEL_V3.get(shn)
        if kern is None:
            kern = _KERNEL_V3[shn] = cp.RawModule(code=_SRC_V3.replace("SHN", str(shn)), options=("--std=c++14",)).get_function("quantile_select_v3")
    return kern


def order_stat_keys_device(cp: Any, xd: Any, ranks: np.ndarray) -> Any:
    """The ``(b, R)`` device uint32 order-preserving keys (``-0.0`` read as ``0.0``) of the values at the ascending distinct ``ranks`` of every sorted row of the ``(b, n)`` device float32 rows
    ``xd`` (no NaN), left on the device for a kernel that compares keys, or ``None`` when one launch cannot answer. No distinct count is made (a negative cap)."""
    b, n = int(xd.shape[0]), int(xd.shape[1])
    ranks = np.asarray(ranks, dtype=np.int64)
    if b == 0 or not select_applies(n, int(ranks.shape[0]), 0):
        return None
    keys = cp.empty((b, int(ranks.shape[0])), dtype=cp.uint32)
    distinct = cp.empty(b, dtype=cp.int32)
    _kernel_v2(cp, int(ranks.shape[0]))((b,), (512,), (cp.ascontiguousarray(xd), np.int64(n), cp.asarray(ranks.astype(np.int32)), np.int32(ranks.shape[0]), keys, distinct, np.int32(-1)))  # launch-ok: the kernel's shared histograms and block reductions are sized for NT = 512 (a compile-time define and its __launch_bounds__)
    return keys


def order_stats_select(cp: Any, xd: Any, ranks: np.ndarray, low_card_cap: int) -> "Optional[tuple[np.ndarray, np.ndarray]]":
    """``(values (b, R) float32 at the ascending distinct ``ranks`` of every sorted row, distinct counts (b,))`` of the ``(b, n)`` device float32 rows ``xd``, or ``None`` when one launch
    cannot answer (see :func:`select_applies`). ``distinct`` is exact up to ``low_card_cap`` and a lower bound above it, and -1 for a row holding a NaN or an infinity (its values
    are then meaningless)."""
    b, n = int(xd.shape[0]), int(xd.shape[1])
    ranks = np.asarray(ranks, dtype=np.int64)
    if b == 0 or not select_applies(n, int(ranks.shape[0]), low_card_cap):
        return None
    keys = cp.empty((b, int(ranks.shape[0])), dtype=cp.uint32)
    distinct = cp.empty(b, dtype=cp.int32)
    args = (cp.ascontiguousarray(xd), np.int64(n), cp.asarray(ranks.astype(np.int32)), np.int32(ranks.shape[0]), keys, distinct, np.int32(low_card_cap))
    _kernel_v3(cp, int(ranks.shape[0]))((b,), (512,), args)  # launch-ok: the kernel's shared histograms and block reductions are sized for NT = 512 (a compile-time define and its __launch_bounds__)
    kh = keys.get()
    bits = kh ^ np.where((kh >> 31) != 0, np.uint32(0x80000000), np.uint32(0xFFFFFFFF))  # the inverse of the order-preserving key map
    return bits.view(np.float32), distinct.get().astype(np.int64)
