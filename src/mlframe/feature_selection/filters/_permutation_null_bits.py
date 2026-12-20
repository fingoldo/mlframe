"""Bit-set backend of the resident order-1 maxT pooled gain floor (``pooled_gain_floor_perms_cupy``).

The histogram backend adds every (candidate, shuffle, row) into a shared-memory table: one atomic per row, 3e11 of them for the 10000-candidate pool of a 100000 x 10000 fit (999 shuffles of the
30000 screen rows, 8 s). The joint count of bin ``a`` and class ``c`` is also ``popcount(bin_a & class_c)`` over 64-row words, and ``launch_family_null`` (``_family_maxt_cuda_bits``) evaluates the
plug-in MI of every (shuffle, column) pair that way with a shuffle's class bit sets in shared memory: ``bins * (classes - 1) / 64`` population counts a row in place of the atomic. This module packs the
two bit-set families on the device from the floor's own operands (the candidate-major scaled codes and the ``(nperm, n)`` shuffles) and folds the Miller-Madow bias into the column constant, so the
kernel's ``(s + const_b - c_a) / n`` is the floor's ``((H(x) + H(y)) - H(x, y_perm)) - bias``.

Selection equivalence: both backends compute the plug-in MI of the same integer contingency tables; the bit-set one sums ``xlogx`` of the counts where the histogram one sums ``-p log p`` of their
frequencies, so the per-shuffle maxima agree to a few ulps (5e-15 measured at 30000 rows, 18 bins, two classes) and the floor, their quantile, is the same.

Backend choice: :func:`floor_bits_applies`, the measured crossover of the two (GTX 1050 Ti, 999 shuffles, 1000 candidates): 30000 rows x 18 bins x 2 classes 0.142 s against 0.397 s, 10 bins 0.063 s
against 0.445 s; 100000 rows x 32 bins x 2 classes 0.320 s against 0.233 s, 10 bins x 5 classes 0.343 s against 0.245 s.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import numpy as np

from pyutilz.performance.gpu_hw_launch import block_size_for

logger = logging.getLogger(__name__)

_C_TYPES = {
    np.dtype(np.int8): "signed char",
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.int16): "short",
    np.dtype(np.uint16): "unsigned short",
    np.dtype(np.int32): "int",
    np.dtype(np.uint32): "unsigned int",
    np.dtype(np.int64): "long long",
}

#: bins x (classes - 1) up to which the bit-set backend runs: 18 measured 2.8x faster, 32 and 40 0.7x (the population counts of a row grow with it, the histogram's atomic does not)
_BITS_MAX_CELL_WORK = 24
_PACK_TILE_BINS = 32  # bin bit sets of one (candidate, word) held in registers by a pack launch
_WORDS_PER_THREAD = 8  # words a pack thread walks, so its bin counts reach px in one atomic a bin
_BITS_BUDGET_CAP_BYTES = 768 * 1024 * 1024  # bit sets of one candidate group, at most
_ROOM_MARGIN_BYTES = 32 * 1024 * 1024  # left free beside a candidate block: the small per-block temporaries (the row maxima, the launch arguments)
_MIN_GROUP = 256  # candidates per group even when the budget is tight (a launch a candidate is far slower)

_PACK_SRC = r"""
#ifndef CAPT
#define CAPT CAP
#endif
#ifndef B0
#define B0 0
#endif
// coalescing-ok: thread kl reads the 64 codes of its word from its own candidate row (the rows are n apart: a sector a lane, reused over the 64 rows through L1); the bit-set writes are coalesced
extern "C" __global__ void pack_cand_bins(const {XT}* __restrict__ x, const long long n, const int ny, const int words, const int k0, const int kg,
                                          unsigned long long* __restrict__ bits, long long* __restrict__ px) {
    // thread (kl, word block): candidate k0 + kl of the candidate-major scaled codes (bin a has code a * ny), WPT words; bits is (cap, words, kg) word-major, px (kg, cap)
    const int kl = blockIdx.x * blockDim.x + threadIdx.x;
    if (kl >= kg) return;
    const {XT}* xc = x + (long long)(k0 + kl) * n;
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
            const int b = (int)xc[r0 + r] / ny - B0;
            #pragma unroll
            for (int a = 0; a < CAPT; ++a) acc[a] |= ((unsigned long long)(b == a)) << r;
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
// coalescing-ok: one warp per 64-row word of one shuffle, lane l reads rows 64w + l and 64w + 32 + l (consecutive codes); the class words come from two ballots
extern "C" __global__ void pack_shuffle_cls(const {YT}* __restrict__ yp, const long long n, const int words, const int n_y, unsigned long long* __restrict__ cls, long long* __restrict__ cnt) {
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int p = blockIdx.y;
    if (w >= words) return;
    const long long r0 = (long long)w * 64 + lane;
    const long long r1 = r0 + 32;
    const int y0 = r0 < n ? (int)yp[(long long)p * n + r0] : -1;
    const int y1 = r1 < n ? (int)yp[(long long)p * n + r1] : -1;
    for (int c = 0; c < n_y; ++c) {
        const unsigned int lo = __ballot_sync(0xffffffffu, y0 == c);
        const unsigned int hi = __ballot_sync(0xffffffffu, y1 == c);
        if (lane == 0) {
            const unsigned long long word = ((unsigned long long)hi << 32) | (unsigned long long)lo;
            cls[((long long)p * n_y + c) * words + w] = word;
            atomicAdd((unsigned long long*)&cnt[(long long)p * n_y + c], (unsigned long long)__popcll(word));
        }
    }
}
"""

_MODULES: dict = {}
_LOCK = threading.Lock()


def _module(cp: Any, xt: str, yt: str, cap: int, b0: int, capt: int) -> Any:
    """The packing kernels for one pair of code types and one bin tile ``b0 .. b0 + capt`` of ``cap`` bins, compiled once per process."""
    key = (xt, yt, int(cap), int(b0), int(capt))
    with _LOCK:
        mod = _MODULES.get(key)
        if mod is None:
            opts = (f"-DCAP={int(cap)}", f"-DB0={int(b0)}", f"-DCAPT={int(capt)}", f"-DWPT={_WORDS_PER_THREAD}")
            mod = _MODULES[key] = cp.RawModule(code=_PACK_SRC.replace("{XT}", xt).replace("{YT}", yt), options=opts)
    return mod


def _bin_tiles(cap: int) -> "list[tuple[int, int]]":
    """``(b0, capt)`` tiles of ``cap`` bins, at most ``_PACK_TILE_BINS`` a tile."""
    return [(b0, min(_PACK_TILE_BINS, cap - b0)) for b0 in range(0, cap, _PACK_TILE_BINS)]


def floor_bits_applies(cp: Any, max_bins: int, n_y: int, n: int) -> bool:
    """Whether the bit-set backend runs for candidates of at most ``max_bins`` bins against ``n_y`` classes over ``n`` rows: the measured crossover (``max_bins * (n_y - 1)`` at most
    ``_BITS_MAX_CELL_WORK``) and a shared-memory family kernel that holds the class bit sets. ``MLFRAME_PERMNULL_BITS=0`` keeps the histogram backend, ``=1`` forces this one wherever it can run."""
    from ._family_maxt_cuda_bits import null_kernel_applies

    forced = os.environ.get("MLFRAME_PERMNULL_BITS", "").strip()
    if forced == "0" or max_bins < 1 or n_y < 2 or n < 1:
        return False
    if not null_kernel_applies(cp, int(n_y), (int(n) + 63) // 64):
        return False
    return forced == "1" or int(max_bins) * (int(n_y) - 1) <= _BITS_MAX_CELL_WORK


def pooled_gain_floor_perms_bits(cp: Any, d_scaled: Any, ncand: int, n: int, nbins: np.ndarray, n_y: int, mm_bias: np.ndarray, d_yperms: Any) -> Any:
    """``(nperm,)`` device vector of the per-shuffle maximum (floored at 0) of the Miller-Madow corrected MI over the pool, from the candidate-major scaled codes ``d_scaled`` (``ncand * n``, candidate
    ``j`` in segment ``j``, bin ``a`` stored as ``a * n_y``), the candidates' bin counts ``nbins`` and the ``(nperm, n)`` device shuffles ``d_yperms``."""
    from ._device_sort_safe import device_room
    from ._family_maxt_cuda_bits import family_null_launcher
    from ._family_maxt_null_v2_njit import xlogx_table

    nperm = int(d_yperms.shape[0])
    words = (n + 63) // 64
    cap = int(np.max(nbins))
    xt = _C_TYPES[np.dtype(d_scaled.dtype)]
    yt = _C_TYPES[np.dtype(d_yperms.dtype)]
    tiles = _bin_tiles(cap)
    mods = [_module(cp, xt, yt, cap, b0, capt) for b0, capt in tiles]

    yp = cp.ascontiguousarray(d_yperms)
    cls = cp.empty((nperm, n_y, words), dtype=cp.uint64)
    cnt = cp.zeros((nperm, n_y), dtype=cp.int64)
    pack_cls = mods[0].get_function("pack_shuffle_cls")
    cls_block = block_size_for(pack_cls, work_items=words * 32)
    pack_cls(((words * 32 + cls_block - 1) // cls_block, nperm), (cls_block,), (yp, np.int64(n), np.int32(words), np.int32(n_y), cls, cnt))
    # Intentional float64: the xlogx table of the plug-in MI; the family kernel takes its element type (and the floor its double-precision maxima) from it
    table = cp.asarray(xlogx_table(n))
    const_b = table[n] - table[cnt].sum(axis=1)
    # Intentional float64: Miller-Madow bias of each candidate, scaled to counts and folded into its column constant
    mm_n = cp.asarray(np.asarray(mm_bias, dtype=np.float64) * float(n))
    n_x_all = cp.asarray(np.ascontiguousarray(nbins, dtype=np.int64))
    launch = family_null_launcher(cp, n_y, words, table, cls, n, cap, nperm)

    # its bit sets, its row of px and of the table[px] gather, its column of the (nperm, cand_block) MI block and its c_a entry
    per_cand = cap * words * 8 + 2 * cap * 8 + nperm * 8 + 8
    per_cand += per_cand // 10  # a tenth over the itemised bytes: the pool rounds each allocation up
    cand_block = int(max(_MIN_GROUP, min(_BITS_BUDGET_CAP_BYTES, int(device_room(cp)) - _ROOM_MARGIN_BYTES) // per_cand))
    best = cp.zeros(nperm, dtype=cp.float64)  # Intentional float64: per-shuffle maxima of the corrected MI, floored at 0 as the histogram backend's running maximum is
    for k0 in range(0, ncand, cand_block):
        kg = min(cand_block, ncand - k0)
        bits = cp.empty((cap, words, kg), dtype=cp.uint64)
        px = cp.zeros((kg, cap), dtype=cp.int64)
        for mod in mods:
            pack = mod.get_function("pack_cand_bins")
            threads = block_size_for(pack, work_items=kg)
            pack(
                ((kg + threads - 1) // threads, (words + _WORDS_PER_THREAD - 1) // _WORDS_PER_THREAD),
                (threads,),
                (d_scaled, np.int64(n), np.int32(n_y), np.int32(words), np.int32(k0), np.int32(kg), bits, px),
            )
        c_a = table[px].sum(axis=1) + mm_n[k0 : k0 + kg]
        part = cp.empty((nperm, kg), dtype=table.dtype)
        launch(bits, n_x_all[k0 : k0 + kg], c_a, px, const_b, kg, part)
        cp.maximum(best, part.max(axis=1), out=best)
        del bits, px, part, c_a
    return best
