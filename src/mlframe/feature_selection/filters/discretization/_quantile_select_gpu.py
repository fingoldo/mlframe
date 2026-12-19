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

_KERNEL: dict = {}
_LOCK = threading.Lock()


def select_enabled() -> bool:
    """Whether the quantile edges take the radix select (``MLFRAME_QUANTILE_SELECT=0`` keeps the sort path)."""
    return os.environ.get("MLFRAME_QUANTILE_SELECT", "1").strip().lower() not in ("0", "false", "off", "no")


def select_applies(n: int, n_ranks: int, low_card_cap: int) -> bool:
    """Whether one launch answers ``n_ranks`` wanted ranks of ``n``-row columns with an exact distinct count up to ``low_card_cap``."""
    return select_enabled() and 1 <= int(n) < 2**31 and 1 <= int(n_ranks) <= MAX_RANKS and 0 <= int(low_card_cap) <= MAX_LOW_CARD_CAP


def _kernel(cp: Any) -> Any:
    """The compiled select kernel, once per process."""
    with _LOCK:
        kern = _KERNEL.get("k")
        if kern is None:
            kern = _KERNEL["k"] = cp.RawModule(code=_SRC, options=("--std=c++14",)).get_function("quantile_select")
    return kern


def order_stats_select(cp: Any, xd: Any, ranks: np.ndarray, low_card_cap: int) -> "Optional[tuple[np.ndarray, np.ndarray]]":
    """``(values (b, R) float32 at the ascending distinct ``ranks`` of every sorted row, distinct counts (b,))`` of the ``(b, n)`` device float32 rows ``xd`` (finite), or ``None`` when one launch
    cannot answer (see :func:`select_applies`). ``distinct`` is exact up to ``low_card_cap`` and a lower bound above it."""
    b, n = int(xd.shape[0]), int(xd.shape[1])
    ranks = np.asarray(ranks, dtype=np.int64)
    if b == 0 or not select_applies(n, int(ranks.shape[0]), low_card_cap):
        return None
    keys = cp.empty((b, int(ranks.shape[0])), dtype=cp.uint32)
    distinct = cp.empty(b, dtype=cp.int32)
    args = (cp.ascontiguousarray(xd), np.int64(n), cp.asarray(ranks.astype(np.int32)), np.int32(ranks.shape[0]), keys, distinct, np.int32(low_card_cap))
    _kernel(cp)((b,), (512,), args)
    kh = keys.get()
    bits = kh ^ np.where((kh >> 31) != 0, np.uint32(0x80000000), np.uint32(0xFFFFFFFF))  # the inverse of the order-preserving key map
    return bits.view(np.float32), distinct.get().astype(np.int64)
