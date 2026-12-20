"""Bit-set permutation noise gate: the ``(P, K)`` plug-in MI of every column against the original and every permuted target, from device bit sets.

The histogram gate bins each column against each of the ``P`` target vectors with one shared-memory atomic per row: ``n`` increments per (column, permutation) block. The joint count of bin ``a``
and class ``c`` is also ``popcount(bin_a & class_c)`` over 64-row words, and ``family_null_bits_v2`` (``_family_maxt_cuda_bits``) evaluates exactly that for every (permutation, column) pair with the class bit
sets of a permutation in shared memory. This module builds the two bit-set families on the device from the resident integer codes and the resident ``(P, n)`` target matrix, so nothing but the ``(P, K)``
MI matrix leaves the device.

The MI is the plug-in value ``(sum xlogx(joint) + n log n - sum xlogx(px) - sum xlogx(py)) / n`` in nats, the same quantity the count-table reduction computes with a different order of additions: the two agree
to a few ulps (selection-equivalent), and rows ``p = 0`` and ``p > 0`` share one arithmetic, so equal joint tables give equal values. The backend (this one or the histogram pair) is a kernel-tuning-cache choice
over rows, columns, classes and bins; the fallback while the host has no entry is the measured crossover of ``nbins * (classes - 1)``.

Streaming: the columns go through the kernels in column blocks (``group`` columns, sized from the free device memory and capped at ``_BUDGET_CAP_BYTES`` of bit sets), so the bit sets of the
whole matrix never exist at once; only the ``(P, K)`` MI, or the ``(K,)`` gated vector, leaves the device.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
from collections import OrderedDict
from typing import Any, Optional

import numpy as np
from mlframe.feature_selection.filters.info_theory.shared import reject_count

from pyutilz.performance.gpu_hw_launch import block_size_for

logger = logging.getLogger(__name__)

MAX_CLASSES = 25  # one class is the remainder of the others; the shared-memory kernel holds up to ``_MAX_CLASSES_V2`` stored classes
PACK_TILE_BINS = 32  # the bin bit sets of one (column, word) a pack launch holds in registers
MAX_BINS = 128  # bins of a column the bit-set gates take, packed in tiles of PACK_TILE_BINS (the rice / knuth rules give 34 to 60 bins at 5000 to 20000 rows; above 32 the pair family gate ran on the host, 120 s a pair)
_C_TYPES = {
    np.dtype(np.int8): "signed char",
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.int16): "short",
    np.dtype(np.int32): "int",
    np.dtype(np.int64): "long long",
}
_BUDGET_CAP_BYTES = 768 * 1024 * 1024  # bit sets of one column group, at most
# Floor on the columns per launch group: when the device has almost no free memory the budget alone shrinks the group to one column, and the
# launch-per-column loop is ~100x slower than the batched one.
_MIN_GROUP_COLUMNS = 1024

_PACK_SRC = r"""
#ifndef CAPT
#define CAPT CAP
#endif
#ifndef B0
#define B0 0
#endif
#ifndef WPT
#define WPT 4
#endif
// coalescing-ok: the strided access is the per-column bin count px[kl * CAP + a], updated once per bin after the word loop: CAP atomics per thread against CAP times words coalesced bit-set writes
extern "C" __global__ void pack_bins(const {DT}* __restrict__ disc, const long long n, const int k_total, const int k0, const int kg, const int words,
                                     const int kout, const int o0, unsigned long long* __restrict__ bits, long long* __restrict__ px) {
    const int kl = blockIdx.x * blockDim.x + threadIdx.x;
    const int w = blockIdx.y;
    if (kl >= kg) return;
    const int col = k0 + kl;
    unsigned long long acc[CAPT];
    #pragma unroll
    for (int a = 0; a < CAPT; ++a) acc[a] = 0ull;
    const long long r0 = (long long)w * 64;
    for (int r = 0; r < 64; ++r) {
        const long long row = r0 + r;
        if (row >= n) break;
        const int code = (int)disc[row * k_total + col];
        #pragma unroll
        for (int a = 0; a < CAPT; ++a) acc[a] |= ((unsigned long long)(code == a + B0)) << r;
    }
    #pragma unroll
    for (int a = 0; a < CAPT; ++a) {
        bits[((long long)(a + B0) * words + w) * kout + o0 + kl] = acc[a];  // kout columns per bit-set row, this launch fills columns o0 .. o0 + kg
        atomicAdd((unsigned long long*)&px[(long long)(o0 + kl) * CAP + a + B0], (unsigned long long)__popcll(acc[a]));
    }
}
// pack_bins with WPT words a thread: the bin counts of a column's words add up in registers and reach px in one atomicAdd a bin a thread (pack_bins made one a bin a word)
// coalescing-ok: as pack_bins, lanes read adjacent columns of one row and write adjacent bit-set words; px takes one atomicAdd a bin a thread
extern "C" __global__ void pack_bins_wpt(const {DT}* __restrict__ disc, const long long n, const int k_total, const int k0, const int kg, const int words,
                                         const int kout, const int o0, unsigned long long* __restrict__ bits, long long* __restrict__ px) {
    const int kl = blockIdx.x * blockDim.x + threadIdx.x;
    if (kl >= kg) return;
    const int col = k0 + kl;
    unsigned int cnt[CAPT];
    #pragma unroll
    for (int a = 0; a < CAPT; ++a) cnt[a] = 0u;
    const int w_end = min(words, (int)(blockIdx.y + 1) * WPT);
    for (int w = blockIdx.y * WPT; w < w_end; ++w) {
        unsigned long long acc[CAPT];
        #pragma unroll
        for (int a = 0; a < CAPT; ++a) acc[a] = 0ull;
        const long long r0 = (long long)w * 64;
        const int rows = (int)min(64LL, n - r0);
        for (int r = 0; r < rows; ++r) {
            const int code = (int)disc[(r0 + r) * k_total + col];
            #pragma unroll
            for (int a = 0; a < CAPT; ++a) acc[a] |= ((unsigned long long)(code == a + B0)) << r;
        }
        #pragma unroll
        for (int a = 0; a < CAPT; ++a) {
            bits[((long long)(a + B0) * words + w) * kout + o0 + kl] = acc[a];
            cnt[a] += (unsigned int)__popcll(acc[a]);
        }
    }
    #pragma unroll
    for (int a = 0; a < CAPT; ++a)
        if (cnt[a]) atomicAdd((unsigned long long*)&px[(long long)(o0 + kl) * CAP + a + B0], (unsigned long long)cnt[a]);
}
extern "C" __global__ void pack_cls(const int* __restrict__ y_all, const long long n, const int words, const int n_y,
                                    unsigned long long* __restrict__ cls, long long* __restrict__ cnt) {
    // One warp per 64-row word: lane l reads rows 64w + l and 64w + 32 + l (consecutive ints, coalesced) and the class masks come from two ballots.
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int p = blockIdx.y;
    if (w >= words) return;
    const long long r0 = (long long)w * 64 + lane;
    const long long r1 = r0 + 32;
    const int y0 = r0 < n ? y_all[(long long)p * n + r0] : -1;
    const int y1 = r1 < n ? y_all[(long long)p * n + r1] : -1;
    #pragma unroll
    for (int c = 0; c < NYC; ++c) {
        const unsigned int lo = __ballot_sync(0xffffffffu, y0 == c);
        const unsigned int hi = __ballot_sync(0xffffffffu, y1 == c);
        if (lane == 0) {
            const unsigned long long word = ((unsigned long long)hi << 32) | (unsigned long long)lo;
            cls[((long long)p * n_y + c) * words + w] = word;
            atomicAdd((unsigned long long*)&cnt[(long long)p * n_y + c], (unsigned long long)__popcll(word));
        }
    }
}
// The code batches of a family are many small device matrices (a few columns each). ``ptrs[b]`` is the device address of element (0, 0) of batch ``b``, ``ld[b]`` its row stride in elements and
// ``bstart`` the first global column of each batch (``nb + 1`` entries): one launch packs or scans all of them in place, the batch of a global column found by binary search.
__device__ __forceinline__ int batch_of(const int* __restrict__ bstart, const int nb, const int g) {
    int lo = 0, hi = nb;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (bstart[mid] <= g) lo = mid; else hi = mid;
    }
    return lo;
}
// coalescing-ok: lanes of a warp read adjacent columns of one batch row (disc[row * ld + col]); the per-column bin count px[(o0 + kl) * CAP + a] is updated once per bin after the word loop, as in pack_bins
extern "C" __global__ void pack_bins_multi(const unsigned long long* __restrict__ ptrs, const long long* __restrict__ ld, const int* __restrict__ bstart, const int nb, const long long n,
                                           const int words, const int g0, const int kg, unsigned long long* __restrict__ bits, long long* __restrict__ px) {
    const int kl = blockIdx.x * blockDim.x + threadIdx.x;
    const int w = blockIdx.y;
    if (kl >= kg) return;
    const int g = g0 + kl;
    const int b = batch_of(bstart, nb, g);
    const {DT}* __restrict__ disc = (const {DT}*)ptrs[b];
    const long long ldb = ld[b];
    const int col = g - bstart[b];
    unsigned long long acc[CAPT];
    #pragma unroll
    for (int a = 0; a < CAPT; ++a) acc[a] = 0ull;
    const long long r0 = (long long)w * 64;
    for (int r = 0; r < 64; ++r) {
        const long long row = r0 + r;
        if (row >= n) break;
        const int code = (int)disc[row * ldb + col];
        #pragma unroll
        for (int a = 0; a < CAPT; ++a) acc[a] |= ((unsigned long long)(code == a + B0)) << r;
    }
    #pragma unroll
    for (int a = 0; a < CAPT; ++a) {
        bits[((long long)(a + B0) * words + w) * kg + kl] = acc[a];
        atomicAdd((unsigned long long*)&px[(long long)kl * CAP + a + B0], (unsigned long long)__popcll(acc[a]));
    }
}
// coalescing-ok: lanes of a warp read adjacent columns of one batch row (disc[row * ld + col]); one thread walks the rows of its column with four independent loads in flight
extern "C" __global__ void colmax_multi(const unsigned long long* __restrict__ ptrs, const long long* __restrict__ ld, const int* __restrict__ bstart, const int nb, const long long n,
                                        const int ntot, long long* __restrict__ out) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ntot) return;
    const int b = batch_of(bstart, nb, g);
    const {DT}* __restrict__ disc = (const {DT}*)ptrs[b];
    const long long ldb = ld[b];
    const int col = g - bstart[b];
    int m0 = (int)disc[col], m1 = m0, m2 = m0, m3 = m0;
    long long r = 1;
    for (; r + 3 < n; r += 4) {
        const int c0 = (int)disc[r * ldb + col], c1 = (int)disc[(r + 1) * ldb + col], c2 = (int)disc[(r + 2) * ldb + col], c3 = (int)disc[(r + 3) * ldb + col];
        m0 = c0 > m0 ? c0 : m0; m1 = c1 > m1 ? c1 : m1; m2 = c2 > m2 ? c2 : m2; m3 = c3 > m3 ? c3 : m3;
    }
    for (; r < n; ++r) {
        const int c0 = (int)disc[r * ldb + col];
        m0 = c0 > m0 ? c0 : m0;
    }
    m0 = m1 > m0 ? m1 : m0; m2 = m3 > m2 ? m3 : m2; m0 = m2 > m0 ? m2 : m0;
    out[g] = (long long)m0 + 1;  // the level count: one more than the largest code
}
// coalescing-ok: as pack_bins_multi, lanes read adjacent columns of a batch row and write adjacent bit-set words; px takes one atomicAdd a bin a thread
// pack_bins_multi with WPT words a thread: the bin counts of a column's words add up in registers and reach px in one atomicAdd a bin a thread (pack_bins_multi made one a
// bin a word: 100000 rows, 180 columns of 10 bins were 2.8 million atomics on 1800 counters)
extern "C" __global__ void pack_bins_multi_wpt(const unsigned long long* __restrict__ ptrs, const long long* __restrict__ ld, const int* __restrict__ bstart, const int nb, const long long n,
                                               const int words, const int g0, const int kg, unsigned long long* __restrict__ bits, long long* __restrict__ px) {
    // coalescing-ok: the thread index is the COLUMN (kl -> col), so the lanes of a warp read adjacent columns of one batch row; ldb is the row step every lane takes together
    const int kl = blockIdx.x * blockDim.x + threadIdx.x;
    if (kl >= kg) return;
    const int g = g0 + kl;
    const int b = batch_of(bstart, nb, g);
    const {DT}* __restrict__ disc = (const {DT}*)ptrs[b];
    const long long ldb = ld[b];
    const int col = g - bstart[b];
    unsigned int cnt[CAPT];
    #pragma unroll
    for (int a = 0; a < CAPT; ++a) cnt[a] = 0u;
    const int w_end = min(words, (int)(blockIdx.y + 1) * WPT);
    for (int w = blockIdx.y * WPT; w < w_end; ++w) {
        unsigned long long acc[CAPT];
        #pragma unroll
        for (int a = 0; a < CAPT; ++a) acc[a] = 0ull;
        const long long r0 = (long long)w * 64;
        const int rows = (int)min(64LL, n - r0);
        for (int r = 0; r < rows; ++r) {
            const int code = (int)disc[(r0 + r) * ldb + col];
            #pragma unroll
            for (int a = 0; a < CAPT; ++a) acc[a] |= ((unsigned long long)(code == a + B0)) << r;
        }
        #pragma unroll
        for (int a = 0; a < CAPT; ++a) {
            bits[((long long)(a + B0) * words + w) * kg + kl] = acc[a];
            cnt[a] += (unsigned int)__popcll(acc[a]);
        }
    }
    #pragma unroll
    for (int a = 0; a < CAPT; ++a)
        if (cnt[a]) atomicAdd((unsigned long long*)&px[(long long)kl * CAP + a + B0], (unsigned long long)cnt[a]);
}
// colmax_multi read every column by one thread walking all n rows (k threads in all: 180 columns kept 6 SMs at about 3 GB/s). colmax_rows_cap splits the rows: block
// (x, b) reads row chunk x of batch b, its lanes laid over (row, column) so that neighbouring lanes read neighbouring codes of a row (a batch of w <= blockDim columns
// takes blockDim / w rows a step; a wider one goes blockDim columns at a time). A lane folds its codes in registers, the block folds per column in shared memory, and one
// atomicMax a column lands in ws[1 + g] (codes offset by 2^31, so the zero of a fresh workspace is below every int code). The last block to arrive (ws[0]) writes the level
// counts out[g] = max + 1 and their maximum cap[0], and puts every word it read back to zero for the next call on the stream.
__device__ __forceinline__ void colmax_publish(unsigned int* __restrict__ ws, long long* __restrict__ out, long long* __restrict__ cap, const int ntot, unsigned int* smax, bool* last) {
    const int t = threadIdx.x;
    if (t == 0) {
        __threadfence();
        *last = atomicAdd(&ws[0], 1u) == gridDim.x * gridDim.y - 1;
    }
    __syncthreads();
    if (!*last) return;
    __threadfence();
    int top = -2147483647 - 1;
    for (int g = t; g < ntot; g += blockDim.x) {
        const int m = (int)(__ldcg(&ws[1 + g]) ^ 0x80000000u);
        ws[1 + g] = 0u;
        out[g] = (long long)m + 1;  // the level count: one more than the largest code
        top = m > top ? m : top;
    }
    if (t == 0) smax[0] = 0u;
    __syncthreads();
    atomicMax(&smax[0], (unsigned int)top ^ 0x80000000u);
    __syncthreads();
    if (t == 0) {
        cap[0] = (long long)(int)(smax[0] ^ 0x80000000u) + 1;
        ws[0] = 0u;
    }
}
extern "C" __global__ void colmax_rows_cap(const unsigned long long* __restrict__ ptrs, const long long* __restrict__ ld, const int* __restrict__ bstart, const int nb, const long long n,
                                           const int ntot, const long long chunk, long long* __restrict__ out, unsigned int* __restrict__ ws, long long* __restrict__ cap) {
    __shared__ unsigned int smax[1024];
    __shared__ bool last;
    const int b = blockIdx.y;
    const int t = threadIdx.x;
    const int w = bstart[b + 1] - bstart[b];
    const {DT}* __restrict__ disc = (const {DT}*)ptrs[b];
    const long long ldb = ld[b];
    const long long r_begin = (long long)blockIdx.x * chunk;
    const long long r_end = min(n, r_begin + chunk);
    for (int c0 = 0; c0 < w; c0 += blockDim.x) {
        const int wc = min(w - c0, (int)blockDim.x);  // columns of this pass
        const int step = blockDim.x / wc;               // rows a pass reads at once
        if (t < wc) smax[t] = 0u;
        __syncthreads();
        const int col = t % wc, lane_row = t / wc;
        if (lane_row < step) {
            int m0 = -2147483647 - 1, m1 = m0, m2 = m0, m3 = m0;
            const {DT}* __restrict__ p = disc + c0 + col;
            long long r = r_begin + lane_row;
            for (; r + 3 * step < r_end; r += 4 * step) {  // four loads in flight a lane
                const int a0 = (int)p[r * ldb], a1 = (int)p[(r + step) * ldb], a2 = (int)p[(r + 2 * step) * ldb], a3 = (int)p[(r + 3 * step) * ldb];
                m0 = a0 > m0 ? a0 : m0; m1 = a1 > m1 ? a1 : m1; m2 = a2 > m2 ? a2 : m2; m3 = a3 > m3 ? a3 : m3;
            }
            for (; r < r_end; r += step) {
                const int a0 = (int)p[r * ldb];
                m0 = a0 > m0 ? a0 : m0;
            }
            m0 = m1 > m0 ? m1 : m0; m2 = m3 > m2 ? m3 : m2; m0 = m2 > m0 ? m2 : m0;
            atomicMax(&smax[col], (unsigned int)m0 ^ 0x80000000u);
        }
        __syncthreads();
        if (t < wc) atomicMax(&ws[1 + bstart[b] + c0 + t], smax[t]);
        __syncthreads();
    }
    colmax_publish(ws, out, cap, ntot, smax, &last);
}
// colmax_rows_cap for batches the host found contiguous (row stride = width), on a 4-byte boundary and at most blockDim wide, of 1- or 2-byte codes: a lane reads a 4-byte
// word (VPW codes) at a time and steps by S words, a multiple of w / gcd(w, VPW), so the codes of its words always belong to the same VPW columns and fold in VPW
// registers; the chunk starts on a multiple of 4 rows, so its words start on the batch's word grid. The codes past the chunk's last whole word go one by one.
extern "C" __global__ void colmax_rows_cap_vec(const unsigned long long* __restrict__ ptrs, const int* __restrict__ bstart, const long long n, const int ntot, const long long chunk,
                                               long long* __restrict__ out, unsigned int* __restrict__ ws, long long* __restrict__ cap) {
    __shared__ unsigned int smax[1024];
    __shared__ bool last;
    constexpr int VPW = sizeof({DT}) >= 4 ? 1 : (int)(4 / sizeof({DT}));  // the module is built for every code type; the host launches this kernel for 1- and 2-byte codes only
    const int b = blockIdx.y;
    const int t = threadIdx.x;
    const int w = bstart[b + 1] - bstart[b];
    const {DT}* __restrict__ disc = (const {DT}*)ptrs[b];
    const long long r_begin = (long long)blockIdx.x * chunk;
    const long long r_end = min(n, r_begin + chunk);
    int gw = VPW;
    while (w % gw) gw >>= 1;
    const int L = w / gw;
    const int S = ((int)blockDim.x / L) * L;
    if (t < w) smax[t] = 0u;
    __syncthreads();
    if (t < S) {
        const long long e_end = r_end * w;
        const long long q_end = e_end / VPW;
        const unsigned int* __restrict__ words = (const unsigned int*)disc;
        int mk[VPW];
        #pragma unroll
        for (int k = 0; k < VPW; ++k) mk[k] = -2147483647 - 1;
        const long long q_first = r_begin * w / VPW + t;
        for (long long q = q_first; q < q_end; q += S) {
            const unsigned int wv = words[q];
            const {DT}* c = (const {DT}*)&wv;
            #pragma unroll
            for (int k = 0; k < VPW; ++k) mk[k] = (int)c[k] > mk[k] ? (int)c[k] : mk[k];
        }
        const int col0 = (int)((q_first * (long long)VPW) % w);
        #pragma unroll
        for (int k = 0; k < VPW; ++k) atomicMax(&smax[(col0 + k) % w], (unsigned int)mk[k] ^ 0x80000000u);
        for (long long e = q_end * VPW + t; e < e_end; e += S) atomicMax(&smax[e % w], (unsigned int)(int)disc[e] ^ 0x80000000u);
    }
    __syncthreads();
    if (t < w) atomicMax(&ws[1 + bstart[b] + t], smax[t]);
    __syncthreads();
    colmax_publish(ws, out, cap, ntot, smax, &last);
}
"""

_modules: dict = {}
_LOCK = threading.Lock()


def _pack_module(cp: Any, cap: int, n_y: int, c_type: str, b0: int = 0, capt: "int | None" = None) -> Any:
    """The compiled packing kernels for ``cap`` bins, ``n_y`` classes and one code type, built once per process. ``b0`` / ``capt``: the tile of bins ``b0 .. b0 + capt`` one launch
    packs (the bit sets of a thread are registers, so a column of more than ``PACK_TILE_BINS`` bins is packed in tiles; the default packs all ``cap`` bins at once).
    """
    capt = int(cap) if capt is None else int(capt)
    key = (cap, n_y, c_type, int(b0), capt)
    with _LOCK:
        mod = _modules.get(key)
        if mod is None:
            opts = [f"-DCAP={int(cap)}", f"-DNYC={int(n_y)}"]
            if b0 or capt != int(cap):
                opts += [f"-DB0={int(b0)}", f"-DCAPT={capt}"]
            mod = cp.RawModule(code=_PACK_SRC.replace("{DT}", c_type), options=tuple(opts))
            _modules[key] = mod
    return mod


def pack_tiles(cap: int) -> "list[tuple[int, int]]":
    """``(b0, capt)`` bin tiles of a ``cap``-bin pack: one tile up to ``PACK_TILE_BINS`` bins, else tiles of that width."""
    if int(cap) <= PACK_TILE_BINS:
        return [(0, int(cap))]
    return [(b0, min(PACK_TILE_BINS, int(cap) - b0)) for b0 in range(0, int(cap), PACK_TILE_BINS)]


_TYPED_MODULES: dict = {}


def typed_module(cp: Any, source: str, c_type: str) -> Any:
    """The compiled kernel ``source`` with its ``{DT}`` placeholder replaced by the C type ``c_type``, built once per process for each source and type."""
    key = (source, c_type)
    with _LOCK:
        mod = _TYPED_MODULES.get(key)
        if mod is None:
            mod = cp.RawModule(code=source.replace("{DT}", c_type))
            _TYPED_MODULES[key] = mod
    return mod


_OBSERVED_LOCK = threading.Lock()
_OBSERVED: "dict[int, tuple[Any, str, np.ndarray]]" = {}  # id(resident codes) -> (weak reference, labels key, plug-in MI of every column against the original labels)
_OBSERVED_MAX = 8


def labels_key(labels: Any) -> str:
    """Content key of a label vector (as int64): which target an observed MI was computed against."""
    from mlframe.utils.disk_cache import hash_array_content

    return str(hash_array_content(np.ascontiguousarray(np.asarray(labels, dtype=np.int64).ravel())))


def remember_observed(codes: Any, key: str, observed: np.ndarray) -> None:
    """Keep the (K,) plug-in MI of the columns of the resident ``codes`` against the labels ``key``, for the stage that scores the same columns next (the family gate)."""
    import weakref

    ident = id(codes)

    def _drop(_ref: Any, ident: int = ident) -> None:
        """Forget the entry when the resident array is freed (a freed array's id can be reused by another one)."""
        with _OBSERVED_LOCK:
            entry = _OBSERVED.get(ident)
            if entry is not None and entry[0] is _ref:
                del _OBSERVED[ident]

    try:
        ref = weakref.ref(codes, _drop)
    except TypeError:  # best-effort: an array that cannot be weakly referenced is not remembered; the family gate then computes its own observed MI
        return
    with _OBSERVED_LOCK:
        _OBSERVED[ident] = (ref, key, observed)
        while len(_OBSERVED) > _OBSERVED_MAX:
            _OBSERVED.pop(next(iter(_OBSERVED)))  # evict-ok: a miss makes the family gate compute its own observed MI


def recall_observed(codes: Any, key: str) -> Optional[np.ndarray]:
    """The (K,) observed MI :func:`remember_observed` kept for exactly this resident array and these labels, or ``None``."""
    with _OBSERVED_LOCK:
        entry = _OBSERVED.get(id(codes))
    if entry is None or entry[0]() is not codes or entry[1] != key:
        return None
    return entry[2]


# GATE MEMO: the external-value route scores the same candidate chunk again when two base columns hold equal values (the pool keeps equal columns under different indices), and the
# gated vector is a pure function of the codes, the shuffled targets, the bin counts and the confidence. Keyed by device content keys of the codes and the targets (16 bytes each cross the
# bus), a repeat costs two hash launches instead of the gate, and its scores are not copied back a second time. The keys cost about a sixth of a gate per column, so only a caller whose
# chunks do repeat opens a :func:`gate_memo_scope`: the external-value route, and the pair search of a fit with more than one FE step (a pair rejected in one step is gated
# again in the next on the same chunk); within one FE step the pair-search chunks never repeat, and hashing them would cost more than every hit saves.
_GATE_MEMO_LOCK = threading.Lock()
_GATE_MEMO: "OrderedDict[tuple, tuple[np.ndarray, Optional[np.ndarray]]]" = OrderedDict()
_GATE_MEMO_MAX_BYTES = 32 << 20
_GATE_MEMO_SCOPE: "contextvars.ContextVar[bool]" = contextvars.ContextVar("mlframe_gate_memo_scope", default=False)


@contextlib.contextmanager
def gate_memo_scope() -> Any:
    """Gate calls made inside the block (on this thread or task) look up and store their results in the gate memo."""
    token = _GATE_MEMO_SCOPE.set(True)
    try:
        yield
    finally:
        _GATE_MEMO_SCOPE.reset(token)


def _gate_memo_key(cp: Any, codes: Any, y_all: Any, nbins: np.ndarray, n_y: int, gate: tuple) -> Optional[tuple]:
    """The memo key of one gate call, or ``None`` when an operand has no content key (a non-contiguous view)."""
    from ._fe_gpu_batch._devices import crit_float_dtype
    from ._fe_resident_operands import _content_hash
    from ._resident_content_key import device_content_key

    codes_key = device_content_key(cp, codes)
    if codes_key is None:
        return None
    y_key = device_content_key(cp, y_all)
    if y_key is None:
        return None
    return (codes_key, y_key, _content_hash(np.ascontiguousarray(nbins)), int(n_y), float(gate[0]), np.dtype(crit_float_dtype()).str)


def _gate_memo_get(key: tuple, need_observed: bool) -> "Optional[tuple[np.ndarray, Optional[np.ndarray]]]":
    """Copies of the stored ``(gated, observed)`` for ``key``; ``None`` on a miss, or when the caller needs the observed vector and the entry has none."""
    with _GATE_MEMO_LOCK:
        hit = _GATE_MEMO.get(key)
        if hit is None or (need_observed and hit[1] is None):
            return None
        _GATE_MEMO.move_to_end(key)
    return hit[0].copy(), None if hit[1] is None else hit[1].copy()


def _gate_memo_put(key: Optional[tuple], gated: np.ndarray, observed: Optional[np.ndarray]) -> None:
    """Store copies of one call's vectors and evict the oldest entries beyond the byte bound."""
    if key is None:
        return
    entry = (gated.copy(), None if observed is None else observed.copy())
    with _GATE_MEMO_LOCK:
        _GATE_MEMO[key] = entry
        _GATE_MEMO.move_to_end(key)
        total = sum(g.nbytes + (0 if o is None else o.nbytes) for g, o in _GATE_MEMO.values())
        while total > _GATE_MEMO_MAX_BYTES and len(_GATE_MEMO) > 1:
            _, (g, o) = _GATE_MEMO.popitem(last=False)  # evict-ok: memo; a miss recomputes the gate
            total -= g.nbytes + (0 if o is None else o.nbytes)


def crit_scores_to_host(cp: Any, vec: Any) -> np.ndarray:
    """Host double precision copy of the device MI vector ``vec``, carried in the criterion dtype: float32 by default (half the bytes), the values the float32 rounding of the double ones.
    Rounding is monotone, so equal values stay equal and an ordering never reverses; two values within one float32 step may become equal."""
    from ._fe_gpu_batch._devices import crit_float_dtype

    # Intentional float64: MI output contract of the gate is double precision (the values carried in the criterion dtype)
    out: np.ndarray = cp.asnumpy(vec.astype(crit_float_dtype(), copy=False)).astype(np.float64, copy=False)
    return out


def bits_gate_mi(d_disc: Any, nbins_arr: np.ndarray, d_y_all: Any, n_y: int, gate: "Optional[tuple]" = None, observed_key: Optional[str] = None) -> Optional[np.ndarray]:
    """``(P, K)`` plug-in MI (host double precision) of every column of the resident ``(n, K)`` codes against every row of the resident ``(P, n)`` target matrix, or ``None`` when the bit-set kernel does not apply.

    ``gate=(min_nonzero_confidence,)`` applies the noise-gate rejection rule on the device and returns the ``(K,)`` gated MI vector instead of the matrix: a column whose MI is positive and that at least
    ``max(1, int(P_perm * (1 - confidence)))`` shuffled targets reach is zeroed, exactly the rule ``_gate_from_mi`` applies on the host. Only K numbers cross the bus, not ``P * K``.

    ``observed_key`` (a :func:`labels_key`) makes the call keep the UNGATED observed MI of every column for :func:`recall_observed`: the vector and the zeroing mask (one bit per column) cross the bus
    instead of the gated vector alone, and the next stage that needs the observed MI of the same columns (the family max-T gate) reads it instead of computing and copying it again.

    The MI vector crosses in the criterion dtype (float32 by default, half the bytes) and is widened on the host: one copy serves the pair search and the family gate, and the family gate
    rounds its own statistics to the same dtype (``_FamilyOnDevice``), so a tie in double precision is a tie here too.

    It declines a code type it has no packing kernel for, more bins than ``MAX_BINS``, class bit sets that do not fit a block's shared memory, and any device failure (the caller then runs the histogram gate).
    """
    try:
        import cupy as cp

        from ._family_maxt_cuda_bits import launch_family_null, null_kernel_applies
        from ._family_maxt_null_v2_njit import xlogx_table

        codes = cp.asarray(d_disc)
        if codes.ndim != 2 or codes.dtype not in _C_TYPES:
            return None
        n, k_total = int(codes.shape[0]), int(codes.shape[1])
        nbins = np.asarray(nbins_arr, dtype=np.int64)
        cap = int(nbins.max()) if nbins.size else 0
        words = (n + 63) // 64
        if n == 0 or k_total == 0 or not 1 <= cap <= MAX_BINS or not null_kernel_applies(cp, n_y, words):
            return None
        y_all = cp.asarray(d_y_all)
        if y_all.dtype != cp.int32:
            y_all = y_all.astype(cp.int32)
        n_perm = int(y_all.shape[0])
        memo_key = _gate_memo_key(cp, codes, y_all, nbins, n_y, gate) if gate is not None and _GATE_MEMO_SCOPE.get() else None
        if memo_key is not None:
            hit = _gate_memo_get(memo_key, observed_key is not None)
            if hit is not None:
                if observed_key is not None and hit[1] is not None:  # need_observed: a hit then always carries the observed vector
                    remember_observed(d_disc, observed_key, hit[1])
                return hit[0]
        mod = _pack_module(cp, cap, n_y, _C_TYPES[codes.dtype])
        cls = cp.empty((n_perm, n_y, words), dtype=cp.uint64)
        cnt = cp.zeros((n_perm, n_y), dtype=cp.int64)
        pack_cls = mod.get_function("pack_cls")
        cls_block = block_size_for(pack_cls, work_items=words * 32)  # a warp per word
        pack_cls(((words * 32 + cls_block - 1) // cls_block, n_perm), (cls_block,), (y_all, np.int64(n), np.int32(words), np.int32(n_y), cls, cnt))
        # Intentional float64: the xlogx table of the MI formula (exact permutation ties); the kernel takes its element type from this buffer
        table = cp.asarray(xlogx_table(n))
        const_b = table[n] - table[cnt].sum(axis=1)
        # the per-column bin counts are constant across a fit's dispatches: a content-keyed resident upload, not a fresh copy per call
        from ._device_sort_safe import device_room
        from ._fe_resident_operands import resident_operand

        n_x_all = resident_operand(nbins, "bits_gate_nbins", dtype=np.int64)
        free_bytes = device_room(cp)  # the room under this stage's pool, not the device-wide free memory (concurrent stages share the card)
        group = max(_MIN_GROUP_COLUMNS, min(_BUDGET_CAP_BYTES, free_bytes // 4) // (cap * words * 8))
        out = cp.empty((n_perm, k_total), dtype=table.dtype)
        for lo in range(0, k_total, group):
            hi = min(lo + group, k_total)
            kg = hi - lo
            bits = cp.empty((cap, words, kg), dtype=cp.uint64)
            px = cp.zeros((kg, cap), dtype=cp.int64)
            for b0, capt in pack_tiles(cap):
                pack_bins = (mod if (b0, capt) == (0, cap) else _pack_module(cp, cap, n_y, _C_TYPES[codes.dtype], b0, capt)).get_function("pack_bins")
                bins_block = block_size_for(pack_bins, work_items=kg)
                pack_bins(((kg + bins_block - 1) // bins_block, words), (bins_block,), (codes, np.int64(n), np.int32(k_total), np.int32(lo), np.int32(kg), np.int32(words), np.int32(kg), np.int32(0), bits, px))
            c_a = table[px].sum(axis=1)
            part = cp.empty((n_perm, kg), dtype=table.dtype)
            launch_family_null(cp, n_y, words, bits, n_x_all[lo:hi], cls, table, c_a, px, const_b, n, cap, kg, n_perm, part)
            out[:, lo:hi] = part
            del bits, px, part
        if gate is not None:
            original = out[0]
            kept = original
            zeroed = None
            n_shuffled = int(out.shape[0]) - 1
            if n_shuffled > 0:
                max_failed = max(1, reject_count(n_shuffled, float(gate[0])))
                failed = ((out[1:] >= original[None, :]) & (original[None, :] > 0)).sum(axis=0)
                zeroed = (original > 0) & (failed >= max_failed)
                kept = cp.where(zeroed, 0.0, original)
            from ._gpu_strict_fe._audit import audit_tag

            # The score table the host search ranks its candidates on: a documented host handoff of one criterion-dtype number (and one mask bit) per scored column, filed
            # under its own tag so the residency audit bounds it per column instead of counting it as an intermediate.
            with audit_tag("noise_gate_scores_host"):
                if observed_key is not None:
                    # The ungated vector and the zeroing mask cross the bus (an eighth of a byte per column more than the gated vector alone); the gated vector is rebuilt on the host with the same values.
                    observed: np.ndarray = crit_scores_to_host(cp, original)
                    gated_host: np.ndarray = observed.copy()
                    if zeroed is not None:
                        # the mask crosses packed, one bit per column
                        packed = cp.asnumpy(cp.packbits(zeroed))
                        gated_host[np.unpackbits(packed, count=int(zeroed.shape[0])).astype(np.bool_)] = 0.0
                    remember_observed(d_disc, observed_key, observed)
                    _gate_memo_put(memo_key, gated_host, observed)
                    return gated_host
                gated: np.ndarray = crit_scores_to_host(cp, kept)
            _gate_memo_put(memo_key, gated, None)
            return gated
        host: np.ndarray = cp.asnumpy(out).astype(np.float64, copy=False)  # Intentional float64: MI output contract of the kernel is double precision
        return host
    except Exception as exc:  # nosec B110 - any device or compile failure falls back to the histogram gate
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "noise_gate.bits_unavailable", logging.WARNING, "bit-set noise gate unavailable (%s: %s); using the histogram gate", type(exc).__name__, exc)
        return None


# --- backend choice (kernel tuning cache) -------------------------------------------------------------------------------------------------------------------

_SWEEP_N_SAMPLES = [4000, 20000]
_SWEEP_N_COLS = [400, 4000, 12000]  # the grid must reach the real column counts: outside it the sweep's reference backend is used
_SWEEP_N_CLASSES = [2, 10, 25]  # 25 is the most classes the bit-set kernel holds; beyond it the gate declines and runs the histogram pair
_SWEEP_N_BINS = [6, 16]
_SWEEP_PERMUTATIONS = 49  # the histogram pair keeps a (P, total bins x classes) int64 counts matrix; fewer permutations keep the largest cell within a 4 GB card
_SALT = 3  # 3: the tolerance follows the crit dtype (the two backends round a float32 MI differently: 74 of 4000 columns 2.8e-8 apart, no gate decision changed)


def _fallback_choice(n_samples: int, n_cols: int, n_classes: int, nbins: int) -> str:
    """The backend while the host has no tuning-cache entry: the bit-set gate wherever its kernel applies (measured 7x faster at 10 bins x 10 classes, and ahead at every swept cell it can run), else the histogram pair."""
    return "bits" if int(nbins) <= MAX_BINS and 2 <= int(n_classes) <= MAX_CLASSES else "hist"


def _sweep_inputs(dims: dict) -> tuple:
    """Synthetic ``(codes, nbins, classes_y, classes_y_safe, freqs_y)`` of the requested rows, columns, classes and bins, with a few columns that carry signal."""
    rng = np.random.default_rng(0)
    n, k, k_y, nb = int(dims["n_samples"]), int(dims["n_cols"]), int(dims["n_classes"]), int(dims["nbins"])
    y = rng.integers(0, k_y, n).astype(np.int64)
    codes = rng.integers(0, nb, (n, k)).astype(np.int8)
    for j in range(min(8, k)):
        keep = rng.random(n) < 0.12 * (j + 1)
        codes[:, j] = np.where(keep, codes[:, j], (y * nb // k_y)).astype(np.int8)
    freqs = np.bincount(y, minlength=k_y).astype(np.float64) / n  # Intentional float64: class frequencies of the MI formula
    return codes, np.full(k, nb, dtype=np.int64), y, y.astype(np.int32), freqs


def _run_sweep() -> list:
    """Sweep the histogram pair against the bit-set gate over rows x columns x classes x bins; fastest equivalent backend per cell."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    from . import batch_mi_noise_gate_gpu as gate
    from ._ktc_fallback import crit_dtype_tolerance

    tol = crit_dtype_tolerance(1e-9, 1e-12, f32_rtol=1e-6, f32_atol=1e-7)
    seed = np.uint64(12345)

    def _call(use_bits: bool):
        """One backend as a sweep variant: the resident noise gate with the bit-set path forced on or off."""

        def run(codes, nbins, y, y_safe, freqs):
            """The gate decision of one backend; raises when the bit-set path declines so the sweep leaves the cell to the histogram pair."""
            import cupy as cp

            token = gate.force_noise_gate_backend("bits" if use_bits else "hist")
            try:
                out = gate.batch_mi_with_noise_gate_cuda_resident(codes, nbins, y, y_safe, freqs, _SWEEP_PERMUTATIONS, seed, 0.99, False, np.int32, None, cp.asarray(codes))
            finally:
                gate.force_noise_gate_backend(token)
            return np.asarray(out)

        return run

    return sweep_backend_grid(
        {"hist": _call(False), "bits": _call(True)},
        {"n_samples": _SWEEP_N_SAMPLES, "n_cols": _SWEEP_N_COLS, "n_classes": _SWEEP_N_CLASSES, "nbins": _SWEEP_N_BINS},
        _sweep_inputs,
        reference="bits",  # outside the swept grid the reference backend is used: the faster path, which falls back to the histogram pair by itself where it declines
        repeats=3,
        equiv_rtol=tol[0],
        equiv_atol=tol[1],
    )


def _register_spec() -> Any:
    """Register the backend choice with the kernel tuning registry (discovered by ``mlframe-tune-kernels``)."""
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    return kernel_tuner(
        kernel_name="noise_gate_bits",
        variant_fns=(),
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_N_SAMPLES), "n_cols": list(_SWEEP_N_COLS), "n_classes": list(_SWEEP_N_CLASSES), "nbins": list(_SWEEP_N_BINS)},
        fallback=_fallback_choice,
        gpu_capable=True,
        salt=_SALT,
        cli_label="noise_gate_bits",
    )


_SPEC = _register_spec()


def noise_gate_backend_choice(n_samples: int, n_cols: int, n_classes: int, nbins: int, *, operands: object = None) -> str:
    """``"bits"`` or ``"hist"`` for this shape: the tuning-cache choice, or the measured-crossover fallback when the cache has no entry or fails."""
    try:
        choice = str(_SPEC.choose(**({"operands": operands} if operands is not None else {}), n_samples=int(n_samples), n_cols=int(n_cols), n_classes=int(n_classes), nbins=int(nbins)))
        if choice in ("bits", "hist"):
            return choice
    except Exception as exc:  # nosec B110 - a failed lookup takes the measured fallback
        logger.debug("noise_gate_bits tuning-cache lookup failed (%s: %s); using the fallback", type(exc).__name__, exc)
    return _fallback_choice(n_samples, n_cols, n_classes, nbins)
