"""The pair maxT null floor against K permuted BINARY targets: counts the outcomes of several permutations with one shared atomic per row.

The package kernel (``_pair_mi_perm_cuda._SRC``) counts, for every row of a pair and every one of K permuted targets, one shared-memory atomic: 25 atomics and 25 target-byte unpackings per row for K = 25 (nvprof,
500000 rows x 300 pairs: 2.18e9 warp instructions, IPC 3.1, issue slots 77 percent, instruction-bound). For a binary target the class of a row under a permutation is one bit. A pass takes ``kb`` permutations
(at most 8): their ``kb`` bits are one byte of a plane of the packed targets, and ONE atomic per row counts the outcome of all of them together in ``hist[cell][outcome]``. The class-1 count of permutation q in a cell
is the sum of the outcomes with bit q set, the cell total the sum of all outcomes: both come out of one in-place superset-sum transform of the ``2 ** kb`` outcomes of a cell (``kb`` parallel steps), and the
cell totals no longer need a pass of their own. The MI of a (cell, class) is the same ``jf * log(jf / (px * py))`` of the same integer counts, summed by one warp per permutation (deterministic order).
nvprof, the same shape: 3.0e8 warp instructions (7 times fewer), 29 ms against 143 ms for 600 pairs (4.9 times), 94 GB/s of the 112 GB/s DRAM peak: what is left is the traffic of the two code columns and one
target byte per row and pass. The values differ from the package kernel by rounding only (about 5e-19).

The number of permutations per pass is limited by the shared memory: ``joint << kb`` counters of 4 bytes per pass. Pairs are therefore grouped by the largest ``kb`` their own joint table allows and each group is
launched with its own ``kb`` (a pair of 5 x 5 bins takes 8 permutations per pass, a pair of 30 x 30 bins 3), so one wide pair does not slow the others.
"""

from __future__ import annotations

import functools
import os
import threading
from typing import Any

import numpy as np

from pyutilz.performance.gpu_hw_launch import block_size_for

from ._column_gather import gather_columns_cm
from ._fe_resident_operands import resident_if_room
from ._kernel_types import render

#: Dynamic shared memory the outcome table may use (the 48 KB every device grants, less the driver's reserve): the same budget as the package kernel.
SHARED_BUDGET_BYTES = 44 * 1024
#: Permutations counted by one atomic: the bits of one byte of a plane.
MAX_PERMS_PER_PASS = 8
#: Rows of a column are padded to this many bytes: the kernel reads 16 rows per load.
ROW_ALIGN = 16

_SRC = render(r"""
extern "C" __global__
void pair_mi_perm_bin(const unsigned char* __restrict__ cols, const long long* __restrict__ pair_a, const long long* __restrict__ pair_b,
                      const int* __restrict__ nbins, const unsigned char* __restrict__ yplanes, const {ACC}* __restrict__ freqs_y,
                      const long long n, const long long stride, const int n_pairs, const int K, const int kb_pass, const long long cap, const {ACC} inv_n,
                      {ACC}* __restrict__ mi_out) {
    extern __shared__ int hist[];
    const int p = blockIdx.x;
    const int tid = threadIdx.x, nt = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, n_warps = nt >> 5;
    const long long a = pair_a[p], b = pair_b[p];
    const long long nb_a = nbins[a], nb_b = nbins[b];
    const bool bad = (nb_a <= 0 || nb_b <= 0 || nb_b > cap / 2 || nb_a > cap / (nb_b * 2));
    if (bad) {
        for (int k = tid; k < K; k += nt) mi_out[(long long)k * n_pairs + p] = 0.0;
        return;
    }
    const int joint = (int)(nb_a * nb_b);
    const unsigned char* ca = cols + a * stride;
    const unsigned char* cb = cols + b * stride;
    const int nbb = (int)nb_b;
    const unsigned int* ca4 = (const unsigned int*)ca;
    const unsigned int* cb4 = (const unsigned int*)cb;
    const long long n4 = n >> 2;
    const {ACC} py0 = freqs_y[0], py1 = freqs_y[1];
    for (int k0 = 0, pass = 0; k0 < K; k0 += kb_pass, ++pass) {
        const int kb = (K - k0 < kb_pass) ? (K - k0) : kb_pass;
        const int outcomes = 1 << kb;
        const unsigned char* yp = yplanes + (long long)pass * stride;
        const unsigned int* yp4 = (const unsigned int*)yp;
        for (int i = tid; i < joint * outcomes; i += nt) hist[i] = 0;
        __syncthreads();
        const long long n16 = n >> 4;
        const uint4* ca16 = (const uint4*)ca;
        const uint4* cb16 = (const uint4*)cb;
        const uint4* yp16 = (const uint4*)yp;
        for (long long g = tid; g < n16; g += nt) {
            const uint4 va = ca16[g], vb = cb16[g], vy = yp16[g];
            const unsigned int wa[4] = {va.x, va.y, va.z, va.w}, wb[4] = {vb.x, vb.y, vb.z, vb.w}, wy[4] = {vy.x, vy.y, vy.z, vy.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int jc = (int)((wa[w] >> (8 * u)) & 0xffu) * nbb + (int)((wb[w] >> (8 * u)) & 0xffu);
                    atomicAdd(&hist[(jc << kb) + (int)((wy[w] >> (8 * u)) & 0xffu)], 1);
                }
            }
        }
        for (long long g = (n16 << 2) + tid; g < n4; g += nt) {
            const unsigned int ra = ca4[g], rb = cb4[g], yw = yp4[g];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int jc = (int)((ra >> (8 * u)) & 0xffu) * nbb + (int)((rb >> (8 * u)) & 0xffu);
                atomicAdd(&hist[(jc << kb) + (int)((yw >> (8 * u)) & 0xffu)], 1);
            }
        }
        for (long long i = (n & ~3LL) + tid; i < n; i += nt) {
            const int jc = (int)ca[i] * nbb + (int)cb[i];
            atomicAdd(&hist[(jc << kb) + (int)yp[i]], 1);
        }
        __syncthreads();
        // superset sums: afterwards hist[cell][0] is the cell total and hist[cell][1 << q] the rows of the cell whose permuted class under q is 1
        for (int q = 0; q < kb; ++q) {
            const int half = outcomes >> 1;
            for (int idx = tid; idx < joint * half; idx += nt) {
                const int c = idx / half, r = idx - c * half;
                const int o = ((r >> q) << (q + 1)) | (r & ((1 << q) - 1));
                hist[(c << kb) + o] += hist[(c << kb) + (o | (1 << q))];
            }
            __syncthreads();
        }
        for (int q = warp; q < kb; q += n_warps) {
            {ACC} loc = 0.0;
            for (int ci = lane; ci < joint; ci += 32) {
                const int fxc = hist[ci << kb];
                if (fxc == 0) continue;
                const int h1 = hist[(ci << kb) + (1 << q)];
                const {ACC} px = ({ACC})fxc * inv_n;
                const int jc0 = fxc - h1;
                if (jc0 != 0 && py0 > 0.0) { const {ACC} jf = ({ACC})jc0 * inv_n; loc += jf * log(jf / (px * py0)); }
                if (h1 != 0 && py1 > 0.0) { const {ACC} jf = ({ACC})h1 * inv_n; loc += jf * log(jf / (px * py1)); }
            }
            for (int off = 16; off > 0; off >>= 1) loc += __shfl_down_sync(0xffffffffu, loc, off);
            if (lane == 0) mi_out[(long long)(k0 + q) * n_pairs + p] = loc;
        }
        __syncthreads();
    }
}
""")

# The table form of the MI of a cell (``_SRC_LUT``, the same kernel but for its last loop; kept beside ``_SRC`` as a version of its own). With the integer counts of a cell (c0 and c1 of its two classes, cx = c0 + c1)
# the plug-in MI is
#   n * MI = sum_cells [T(c0) + T(c1) - T(cx)] - T(n0) - T(n1) + T(n),   T(c) = c ln c,
# and the class totals n0, n1 are the sums of the cells' counts, so a table of T(c) for c = 0 .. n replaces the two double-precision logarithms of every non-empty cell and every permutation by three loads.
# Win axis: a big joint table. The logarithm in double precision (1/32 of the single rate on a GeForce card) is the cost of ``_SRC`` there: a 48 x 48 pair (2304 cells, 2 permutations a pass) took 19 us a pass at
# 55000 rows, 27000 or 110000 alike (0.67 to 0.19 ns a row), so the rows are not what it spends its time on. For a table of a few dozen cells the two kernels run alike. The values are those of ``_SRC`` up to
# rounding (the sums are of integers' T values in double precision).
_SRC_LUT = render(r"""
extern "C" __global__
void pair_mi_perm_bin(const unsigned char* __restrict__ cols, const long long* __restrict__ pair_a, const long long* __restrict__ pair_b,
                      const int* __restrict__ nbins, const unsigned char* __restrict__ yplanes, const {ACC}* __restrict__ xlogx,
                      const long long n, const long long stride, const int n_pairs, const int K, const int kb_pass, const long long cap, const {ACC} inv_n,
                      {ACC}* __restrict__ mi_out) {
    extern __shared__ int hist[];
    __shared__ {ACC} red_loc[32];
    __shared__ int red_ones[32];
    const int p = blockIdx.x;
    const int tid = threadIdx.x, nt = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, n_warps = nt >> 5;
    const long long a = pair_a[p], b = pair_b[p];
    const long long nb_a = nbins[a], nb_b = nbins[b];
    const bool bad = (nb_a <= 0 || nb_b <= 0 || nb_b > cap / 2 || nb_a > cap / (nb_b * 2));
    if (bad) {
        for (int k = tid; k < K; k += nt) mi_out[(long long)k * n_pairs + p] = 0.0;
        return;
    }
    const int joint = (int)(nb_a * nb_b);
    const unsigned char* ca = cols + a * stride;
    const unsigned char* cb = cols + b * stride;
    const int nbb = (int)nb_b;
    const unsigned int* ca4 = (const unsigned int*)ca;
    const unsigned int* cb4 = (const unsigned int*)cb;
    const long long n4 = n >> 2;
    for (int k0 = 0, pass = 0; k0 < K; k0 += kb_pass, ++pass) {
        const int kb = (K - k0 < kb_pass) ? (K - k0) : kb_pass;
        const int outcomes = 1 << kb;
        const unsigned char* yp = yplanes + (long long)pass * stride;
        const unsigned int* yp4 = (const unsigned int*)yp;
        for (int i = tid; i < joint * outcomes; i += nt) hist[i] = 0;
        __syncthreads();
        const long long n16 = n >> 4;
        const uint4* ca16 = (const uint4*)ca;
        const uint4* cb16 = (const uint4*)cb;
        const uint4* yp16 = (const uint4*)yp;
        for (long long g = tid; g < n16; g += nt) {
            const uint4 va = ca16[g], vb = cb16[g], vy = yp16[g];
            const unsigned int wa[4] = {va.x, va.y, va.z, va.w}, wb[4] = {vb.x, vb.y, vb.z, vb.w}, wy[4] = {vy.x, vy.y, vy.z, vy.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int jc = (int)((wa[w] >> (8 * u)) & 0xffu) * nbb + (int)((wb[w] >> (8 * u)) & 0xffu);
                    atomicAdd(&hist[(jc << kb) + (int)((wy[w] >> (8 * u)) & 0xffu)], 1);
                }
            }
        }
        for (long long g = (n16 << 2) + tid; g < n4; g += nt) {
            const unsigned int ra = ca4[g], rb = cb4[g], yw = yp4[g];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int jc = (int)((ra >> (8 * u)) & 0xffu) * nbb + (int)((rb >> (8 * u)) & 0xffu);
                atomicAdd(&hist[(jc << kb) + (int)((yw >> (8 * u)) & 0xffu)], 1);
            }
        }
        for (long long i = (n & ~3LL) + tid; i < n; i += nt) {
            const int jc = (int)ca[i] * nbb + (int)cb[i];
            atomicAdd(&hist[(jc << kb) + (int)yp[i]], 1);
        }
        __syncthreads();
        // superset sums: afterwards hist[cell][0] is the cell total and hist[cell][1 << q] the rows of the cell whose permuted class under q is 1
        for (int q = 0; q < kb; ++q) {
            const int half = outcomes >> 1;
            for (int idx = tid; idx < joint * half; idx += nt) {
                const int c = idx / half, r = idx - c * half;
                const int o = ((r >> q) << (q + 1)) | (r & ((1 << q) - 1));
                hist[(c << kb) + o] += hist[(c << kb) + (o | (1 << q))];
            }
            __syncthreads();
        }
        // the cells of one permutation are shared by ``wpq`` warps (all the warps of the block when kb is small); the partial sums of the warps are added in a fixed order, so the value is deterministic
        const int wpq = (n_warps > kb) ? n_warps / kb : 1;
        for (int w = warp; w < kb * wpq; w += n_warps) {
            const int q = w / wpq, sub = w - q * wpq;
            {ACC} loc = 0.0;
            int ones = 0;
            for (int ci = sub * 32 + lane; ci < joint; ci += wpq * 32) {
                const int fxc = hist[ci << kb];
                if (fxc == 0) continue;
                const int h1 = hist[(ci << kb) + (1 << q)];
                loc += xlogx[fxc - h1] + xlogx[h1] - xlogx[fxc];
                ones += h1;
            }
            for (int off = 16; off > 0; off >>= 1) {
                loc += __shfl_down_sync(0xffffffffu, loc, off);
                ones += __shfl_down_sync(0xffffffffu, ones, off);
            }
            if (lane == 0) { red_loc[w] = loc; red_ones[w] = ones; }
        }
        __syncthreads();
        if (tid < kb) {
            {ACC} loc = 0.0;
            int ones = 0;
            for (int s = 0; s < wpq; ++s) { loc += red_loc[tid * wpq + s]; ones += red_ones[tid * wpq + s]; }
            mi_out[(long long)(k0 + tid) * n_pairs + p] = (loc - xlogx[(int)n - ones] - xlogx[ones] + xlogx[(int)n]) * inv_n;
        }
        __syncthreads();
    }
}
""")

# Version 3 (``_SRC_LUT16``): ``_SRC_LUT`` with two 16-bit counters in each 32-bit shared word. The kernel reads two code columns and a target plane for every row of every pass
# and is at the memory limit of that algorithm, so the lever is the number of passes: a 48 x 48 pair fits 3 permutations a pass instead of 2 in the same
# shared budget (9 passes instead of 13 for 25 permutations), a 32 x 32 pair 4 instead of 3. A cell count is at most the row count, so this form is used below 65536 rows
# (the scaled floor's subsample is 55296 rows for 48 bins); the superset sums add whole words (no carry: a sum is at most the row count) and bit 0 inside a word.
# The counts are those of version 2; the MI differs by summation order only (2e-15 on values up to 0.34): 181.6 -> 148.3 ms for 6000 pairs of 48 x 48 at 55296 rows (1.22 x),
# 127.8 -> 102.3 ms at 32 x 32 (1.25 x). Win axis: any table whose permutations per pass grow with half-width counters; tables that already take 8 a pass gain nothing.
_SRC_LUT16 = render(r"""
extern "C" __global__
void pair_mi_perm_bin(const unsigned char* __restrict__ cols, const long long* __restrict__ pair_a, const long long* __restrict__ pair_b,
                      const int* __restrict__ nbins, const unsigned char* __restrict__ yplanes, const {ACC}* __restrict__ xlogx,
                      const long long n, const long long stride, const int n_pairs, const int K, const int kb_pass, const long long cap, const {ACC} inv_n,
                      {ACC}* __restrict__ mi_out) {
    extern __shared__ unsigned int hist[];
    __shared__ {ACC} red_loc[32];
    __shared__ int red_ones[32];
    const int p = blockIdx.x;
    const int tid = threadIdx.x, nt = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, n_warps = nt >> 5;
    const long long a = pair_a[p], b = pair_b[p];
    const long long nb_a = nbins[a], nb_b = nbins[b];
    const bool bad = (nb_a <= 0 || nb_b <= 0 || nb_b > cap / 2 || nb_a > cap / (nb_b * 2));
    if (bad) {
        for (int k = tid; k < K; k += nt) mi_out[(long long)k * n_pairs + p] = 0.0;
        return;
    }
    const int joint = (int)(nb_a * nb_b);
    const unsigned char* ca = cols + a * stride;
    const unsigned char* cb = cols + b * stride;
    const int nbb = (int)nb_b;
    const unsigned int* ca4 = (const unsigned int*)ca;
    const unsigned int* cb4 = (const unsigned int*)cb;
    const long long n4 = n >> 2;
    for (int k0 = 0, pass = 0; k0 < K; k0 += kb_pass, ++pass) {
        const int kb = (K - k0 < kb_pass) ? (K - k0) : kb_pass;
        const int outcomes = 1 << kb;
        const unsigned char* yp = yplanes + (long long)pass * stride;
        const unsigned int* yp4 = (const unsigned int*)yp;
        const int words = outcomes >> 1;
        for (int i = tid; i < joint * words; i += nt) hist[i] = 0u;
        __syncthreads();
        const long long n16 = n >> 4;
        const uint4* ca16 = (const uint4*)ca;
        const uint4* cb16 = (const uint4*)cb;
        const uint4* yp16 = (const uint4*)yp;
        for (long long g = tid; g < n16; g += nt) {
            const uint4 va = ca16[g], vb = cb16[g], vy = yp16[g];
            const unsigned int wa[4] = {va.x, va.y, va.z, va.w}, wb[4] = {vb.x, vb.y, vb.z, vb.w}, wy[4] = {vy.x, vy.y, vy.z, vy.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int jc = (int)((wa[w] >> (8 * u)) & 0xffu) * nbb + (int)((wb[w] >> (8 * u)) & 0xffu);
                    { const int o = (int)((wy[w] >> (8 * u)) & 0xffu); atomicAdd(&hist[(jc << (kb - 1)) + (o >> 1)], (o & 1) ? 0x10000u : 1u); }
                }
            }
        }
        for (long long g = (n16 << 2) + tid; g < n4; g += nt) {
            const unsigned int ra = ca4[g], rb = cb4[g], yw = yp4[g];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int jc = (int)((ra >> (8 * u)) & 0xffu) * nbb + (int)((rb >> (8 * u)) & 0xffu);
                { const int o = (int)((yw >> (8 * u)) & 0xffu); atomicAdd(&hist[(jc << (kb - 1)) + (o >> 1)], (o & 1) ? 0x10000u : 1u); }
            }
        }
        for (long long i = (n & ~3LL) + tid; i < n; i += nt) {
            const int jc = (int)ca[i] * nbb + (int)cb[i];
            { const int o = (int)yp[i]; atomicAdd(&hist[(jc << (kb - 1)) + (o >> 1)], (o & 1) ? 0x10000u : 1u); }
        }
        __syncthreads();
        // superset sums: afterwards hist[cell][0] is the cell total and hist[cell][1 << q] the rows of the cell whose permuted class under q is 1
        for (int idx = tid; idx < joint * words; idx += nt) { const unsigned int v = hist[idx]; hist[idx] = v + (v >> 16); }
        __syncthreads();
        for (int q = 1; q < kb; ++q) {
            const int half = words >> 1, qq = q - 1;
            for (int idx = tid; idx < joint * half; idx += nt) {
                const int c = idx / half, r = idx - c * half;
                const int o = ((r >> qq) << (qq + 1)) | (r & ((1 << qq) - 1));
                hist[c * words + o] += hist[c * words + (o | (1 << qq))];
            }
            __syncthreads();
        }
        // the cells of one permutation are shared by ``wpq`` warps (all the warps of the block when kb is small); the partial sums of the warps are added in a fixed order, so the value is deterministic
        const int wpq = (n_warps > kb) ? n_warps / kb : 1;
        for (int w = warp; w < kb * wpq; w += n_warps) {
            const int q = w / wpq, sub = w - q * wpq;
            {ACC} loc = 0.0;
            int ones = 0;
            for (int ci = sub * 32 + lane; ci < joint; ci += wpq * 32) {
                const int fxc = (int)(hist[ci * words] & 0xffffu);
                if (fxc == 0) continue;
                const int h1 = (q == 0) ? (int)(hist[ci * words] >> 16) : (int)(hist[ci * words + (1 << (q - 1))] & 0xffffu);
                loc += xlogx[fxc - h1] + xlogx[h1] - xlogx[fxc];
                ones += h1;
            }
            for (int off = 16; off > 0; off >>= 1) {
                loc += __shfl_down_sync(0xffffffffu, loc, off);
                ones += __shfl_down_sync(0xffffffffu, ones, off);
            }
            if (lane == 0) { red_loc[w] = loc; red_ones[w] = ones; }
        }
        __syncthreads();
        if (tid < kb) {
            {ACC} loc = 0.0;
            int ones = 0;
            for (int s = 0; s < wpq; ++s) { loc += red_loc[tid * wpq + s]; ones += red_ones[tid * wpq + s]; }
            mi_out[(long long)(k0 + tid) * n_pairs + p] = (loc - xlogx[(int)n - ones] - xlogx[ones] + xlogx[(int)n]) * inv_n;
        }
        __syncthreads();
    }
}
""")

# Version 4 (``_SRC_WARP``): ``_SRC_LUT`` (32-bit counters) built once per permutations-a-pass ``KB``. The fit's shape (100000 rows, 1008 columns, all 507528 pairs, K = 25, mostly 18 x 18 bins)
# took 8.3 s of the fit's device time in one call. nvprof of version 2 on 2016 such pairs: 26.7 ms, issue slots 63 percent, 42 percent of the stalls on execution dependencies, 56 registers so
# one block of 1024 threads an SM (occupancy 0.56); with 10 percent of ones in the target 72.4 ms (37 to 52 shared transactions a request). The changes:
#   * the superset sums ran ``kb`` block-wide loops with an integer division each and ``kb + 2`` barriers a pass, about as many instructions as the rows: here one warp transforms
#     ``32 / lanes`` cells at once by shuffles (a cell's outcomes over the lanes, the bits above the fifth in registers), zeroes the cell and leaves (total, class-1 count) of each
#     permutation in two words of the cell; the MI loop of version 2 reads and zeroes them, every lane busy (the double-precision adds run at 1/32 rate here, so adding the MI terms in the
#     transform, where 5 lanes of 32 hold a permutation's count, was slower: 24.3 ms). Three barriers a pass;
#   * the row index ``(a * nb_b + b) << kb | y`` took a 32-bit multiply (three XMADs on this card) and byte extracts a row: two rows ride the 16-bit halves of one word
#     (``__byte_perm`` pulls bytes 0 and 2 or 1 and 3), one multiply and one shift by the compile-time ``KB`` serve both; 32 registers, two blocks an SM (occupancy 0.99);
#   * the bank of ``hist[cell << kb | y]`` is the outcome ``y`` alone for ``kb >= 5``: an imbalanced target put most of a warp's atomics in one bank. The outcome is stored XOR the low
#     bits of the b code, which spreads the banks over the cells.
# nvprof, the same 2016 pairs: 21.0 ms against 26.7 (1.27 x) for a balanced target, 23.4 against 73.4 ms (3.1 x) with 10 percent of ones. What is left is the rows' shared atomics: random
# addresses conflict 3.6 ways a warp on average, about 11 ms of the 21 at 1.75 GHz. The counts are those of version 2; the MI differs by summation order only (2e-15).
_SRC_WARP = render(r"""
#ifndef KB
#define KB 5
#endif
#define OUTC (1 << KB)
#define LPC (OUTC < 32 ? OUTC : 32)
#define VPL (OUTC / LPC)
#define CPW (32 / LPC)
#define SMASK (LPC - 1)
#define NHI (KB > 5 ? KB - 5 : 1)
// two blocks of 1024 threads an SM (at most 32 registers a thread) where an SM holds 2048 threads; one elsewhere (1024 or 1536 threads an SM)
#ifndef MINB
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 750 || __CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000)
#define MINB (KB > 5 ? 1 : 2)
#else
#define MINB 1
#endif
#endif
#define ROW_WORD(A, B, Y) {                                                                                                  \
        const unsigned ae = __byte_perm(A, 0u, 0x4240), ao = __byte_perm(A, 0u, 0x4341);                                    \
        const unsigned be = __byte_perm(B, 0u, 0x4240), bo = __byte_perm(B, 0u, 0x4341);                                    \
        const unsigned ye = __byte_perm(Y, 0u, 0x4240), yo = __byte_perm(Y, 0u, 0x4341);                                    \
        const unsigned oe = (ae * m4 + (((be << KB) + (ye ^ (be & sw))) << 2)), oo = (ao * m4 + (((bo << KB) + (yo ^ (bo & sw))) << 2)); \
        atomicAdd((int*)(hb + (oe & 0xffffu)), 1); atomicAdd((int*)(hb + (oe >> 16)), 1);                                    \
        atomicAdd((int*)(hb + (oo & 0xffffu)), 1); atomicAdd((int*)(hb + (oo >> 16)), 1); }

extern "C" __global__ __launch_bounds__(1024, MINB)
void pair_mi_perm_bin_warp(const unsigned char* __restrict__ cols, const long long* __restrict__ pair_a, const long long* __restrict__ pair_b,
                           const int* __restrict__ nbins, const unsigned char* __restrict__ yplanes, const {ACC}* __restrict__ xlogx,
                           const long long n, const long long stride, const int n_pairs, const int K, const int kb_pass, const long long cap, const {ACC} inv_n,
                           {ACC}* __restrict__ mi_out) {
    extern __shared__ int hist[];
    __shared__ {ACC} red_loc[32];
    __shared__ int red_ones[32];
    const int p = blockIdx.x;
    const int tid = threadIdx.x, nt = blockDim.x;
    const int lane = tid & 31, warp = tid >> 5, n_warps = nt >> 5;
    const long long a = pair_a[p], b = pair_b[p];
    const long long nb_a = nbins[a], nb_b = nbins[b];
    const bool bad = (nb_a <= 0 || nb_b <= 0 || nb_b > cap / 2 || nb_a > cap / (nb_b * 2));
    if (bad) {
        for (int k = tid; k < K; k += nt) mi_out[(long long)k * n_pairs + p] = 0.0;
        return;
    }
    const int joint = (int)(nb_a * nb_b);
    const int nbb = (int)nb_b;
    // c / nbb by one multiply-high: exact while c * nbb < 2^32 (c < 2^14 cells, nbb < 2^8). The reciprocal of nbb = 1 is 2^32 and wraps to 0, so a
    // one-bin b (its code is always 0, as is the swizzle) takes s = 0 below: before, s was c & SMASK and the q counts of such a pair were read from other outcomes
    const unsigned inv_nbb = 0xffffffffu / (unsigned)nbb + 1u;
    const unsigned char* ca = cols + a * stride;
    const unsigned char* cb = cols + b * stride;
    char* hb = (char*)hist;
    // byte step of one a code: below 2^16 (the table fits 48 KB), so the products of both 16-bit halves stay in their halves
    const unsigned m4 = (unsigned)((nbb << KB) << 2);
    const unsigned sw = (unsigned)SMASK * 0x00010001u;
    // the group of lanes that holds one cell, and this lane's place in it
    const int grp = lane / LPC, gl = lane % LPC;
    for (int i = tid; i < joint * OUTC; i += nt) hist[i] = 0;
    __syncthreads();
    for (int k0 = 0, pass = 0; k0 < K; k0 += KB, ++pass) {
        const int kb = (K - k0 < KB) ? (K - k0) : KB;
        const unsigned char* yp = yplanes + (long long)pass * stride;
        const int n16 = (int)(n >> 4), n4 = (int)(n >> 2);
        const uint4* ca16 = (const uint4*)ca;
        const uint4* cb16 = (const uint4*)cb;
        const uint4* yp16 = (const uint4*)yp;
        for (int g = tid; g < n16; g += nt) {
            const uint4 va = ca16[g], vb = cb16[g], vy = yp16[g];
            ROW_WORD(va.x, vb.x, vy.x)
            ROW_WORD(va.y, vb.y, vy.y)
            ROW_WORD(va.z, vb.z, vy.z)
            ROW_WORD(va.w, vb.w, vy.w)
        }
        for (int g = (n16 << 2) + tid; g < n4; g += nt) {
            const unsigned wa = ((const unsigned*)ca)[g], wb = ((const unsigned*)cb)[g], wy = ((const unsigned*)yp)[g];
            ROW_WORD(wa, wb, wy)
        }
        for (int i = (n4 << 2) + tid; i < (int)n; i += nt) {
            const unsigned bi = cb[i];
            atomicAdd(&hist[(((int)ca[i] * nbb + (int)bi) << KB) + (int)(yp[i] ^ (bi & SMASK))], 1);
        }
        __syncthreads();
        // one warp step: CPW cells, a cell's OUTC outcomes over LPC lanes and VPL registers; the superset sums leave the cell total in logical outcome 0
        // and the class-1 count of permutation q in logical outcome 1 << q. The step zeroes the cell and writes the pair (total, count of q) to the words
        // 2q and 2q + 1 of the cell turned by the cell index (so the lanes of the MI loop below read other banks)
        for (int c0 = warp * CPW; c0 < joint; c0 += n_warps * CPW) {
            const int c = c0 + grp;
            const bool live = c < joint;
            const int s = (live && nbb > 1) ? ((c - (int)__umulhi((unsigned)c, inv_nbb) * nbb) & SMASK) : 0;
            int v[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) {
                const int at = (c << KB) + j * LPC + gl;
                v[j] = live ? hist[at] : 0;
                if (live) hist[at] = 0;
            }
#pragma unroll
            for (int qb = 1; qb < VPL; qb <<= 1) {
#pragma unroll
                for (int j = 0; j < VPL; ++j) if (!(j & qb)) v[j] += v[j | qb];
            }
#pragma unroll
            for (int qb = 1; qb < LPC; qb <<= 1) {
#pragma unroll
                for (int j = 0; j < VPL; ++j) {
                    const int o = __shfl_xor_sync(0xffffffffu, v[j], qb);
                    if (!((gl ^ s) & qb)) v[j] += o;
                }
            }
            // logical outcome gl sits on physical lane gl ^ s of the group
#pragma unroll
            for (int j = 0; j < VPL; ++j) v[j] = __shfl_sync(0xffffffffu, v[j], grp * LPC + (gl ^ s));
            const int fxc = __shfl_sync(0xffffffffu, v[0], grp * LPC);
            __syncwarp();
            if (live) {
                int* cell = hist + (c << KB);
                if (gl != 0 && (gl & (gl - 1)) == 0) {
                    const int q = 31 - __clz(gl);
                    if (q < kb) { cell[(c + 2 * q) & SMASK] = fxc; cell[(c + 2 * q + 1) & SMASK] = v[0]; }
                }
#pragma unroll
                for (int h = 0; h < NHI; ++h) {
                    if (KB > 5 && gl == 0 && 5 + h < kb) { cell[(c + 10 + 2 * h) & SMASK] = fxc; cell[(c + 11 + 2 * h) & SMASK] = v[(1 << h) % VPL]; }
                }
            }
        }
        __syncthreads();
        // the cells of one permutation are shared by ``wpq`` warps; each (cell, permutation) pair is read and zeroed by one lane, the partial sums of the warps added in a fixed order
        const int wpq = (n_warps > kb) ? n_warps / kb : 1;
        for (int w = warp; w < kb * wpq; w += n_warps) {
            const int q = w / wpq, sub = w - q * wpq;
            const int slot = (q < 5) ? 2 * q : 10 + 2 * (q - 5);
            {ACC} loc = 0.0;
            int ones = 0;
            for (int ci = sub * 32 + lane; ci < joint; ci += wpq * 32) {
                int* cell = hist + (ci << KB);
                const int i0 = (ci + slot) & SMASK, i1 = (ci + slot + 1) & SMASK;
                const int fxc = cell[i0], h1 = cell[i1];
                cell[i0] = 0;
                cell[i1] = 0;
                if (fxc == 0) continue;
                loc += xlogx[fxc - h1] + xlogx[h1] - xlogx[fxc];
                ones += h1;
            }
            for (int off = 16; off > 0; off >>= 1) {
                loc += __shfl_down_sync(0xffffffffu, loc, off);
                ones += __shfl_down_sync(0xffffffffu, ones, off);
            }
            if (lane == 0) { red_loc[w] = loc; red_ones[w] = ones; }
        }
        __syncthreads();
        if (tid < kb) {
            {ACC} loc = 0.0;
            int ones = 0;
            for (int t = 0; t < wpq; ++t) { loc += red_loc[tid * wpq + t]; ones += red_ones[tid * wpq + t]; }
            mi_out[(long long)(k0 + tid) * n_pairs + p] = (loc - xlogx[(int)n - ones] - xlogx[ones] + xlogx[(int)n]) * inv_n;
        }
    }
}
""")


# Version 5 (``_SRC_LUT16S``): version 3 (two 16-bit counters a word) with a bank swizzle. Version 3 put the row of outcome ``o`` of cell ``jc`` in word ``jc * words + o / 2``:
# with ``words >= 32`` the bank is the outcome alone, so a target of few ones put most of a warp's atomics in one bank. Here the word of an outcome is ``o / 2`` XOR the low
# bits of the cell index, so the banks spread over the cells, and the superset sums and the MI loop read a cell through the same XOR (no division: version 4's swizzle by the
# b code needs ``c mod nb_b`` per cell, which cost 5 percent here). 100000 rows, 3000 pairs, K = 25, GTX 1050 Ti, min of 5, version 4 / 3 / 5 in ms:
#   half ones    4 bins 56.2 / 56.4 / 55.7, 8 bins 64.7 / 56.0 / 58.9, 18 bins 67.3 / 64.8 / 65.4, 32 bins 99.8 / 85.9 / 83.7, 48 bins 139.1 / 104.7 / 106.4;
#   10 % ones    66.3 / 94.0 / 57.4, 66.6 / 97.1 / 58.3, 69.8 / 99.2 / 66.0, 112.3 / 107.7 / 92.6, 156.3 / 116.9 / 117.1;
#   2 % ones     70.6 / 122.9 / 56.5, 68.4 / 128.3 / 57.5, 69.0 / 119.7 / 66.5, 116.2 / 120.0 / 97.1, 163.8 / 123.5 / 123.5.
# Version 5 is 1.01 to 1.33 times version 4 in every case (more permutations a pass from 32 bins, fewer conflicts below) and as fast as version 3 with half ones. The counts are
# version 3's. Rejected: the b-code swizzle of version 4 (equal on imbalanced targets, 3 to 7 percent slower than version 3 with half ones); two blocks an SM
# (``__launch_bounds__(1024, 2)``: 32 registers, an 8-byte spill, the SM's shared memory split between two tables) 0.87 to 1.03 times this form.
_SRC_LUT16S = _SRC_LUT16
for _old, _new, _times in (
    ("const int words = outcomes >> 1;", "const int words = outcomes >> 1;\n        const int wmask = words - 1;", 1),
    (
        (
            "const int jc = (int)((wa[w] >> (8 * u)) & 0xffu) * nbb + (int)((wb[w] >> (8 * u)) & 0xffu);\n"
            "                    { const int o = (int)((wy[w] >> (8 * u)) & 0xffu); atomicAdd(&hist[(jc << (kb - 1)) + (o >> 1)], (o & 1) ? 0x10000u : 1u); }"
        ),
        (
            "const int jc = (int)((wa[w] >> (8 * u)) & 0xffu) * nbb + (int)((wb[w] >> (8 * u)) & 0xffu);\n"
            "                    { const int o = (int)((wy[w] >> (8 * u)) & 0xffu); atomicAdd(&hist[(jc << (kb - 1)) + ((o >> 1) ^ (jc & wmask))], (o & 1) ? 0x10000u : 1u); }"
        ),
        1,
    ),
    (
        (
            "const int jc = (int)((ra >> (8 * u)) & 0xffu) * nbb + (int)((rb >> (8 * u)) & 0xffu);\n"
            "                { const int o = (int)((yw >> (8 * u)) & 0xffu); atomicAdd(&hist[(jc << (kb - 1)) + (o >> 1)], (o & 1) ? 0x10000u : 1u); }"
        ),
        (
            "const int jc = (int)((ra >> (8 * u)) & 0xffu) * nbb + (int)((rb >> (8 * u)) & 0xffu);\n"
            "                { const int o = (int)((yw >> (8 * u)) & 0xffu); atomicAdd(&hist[(jc << (kb - 1)) + ((o >> 1) ^ (jc & wmask))], (o & 1) ? 0x10000u : 1u); }"
        ),
        1,
    ),
    (
        (
            "const int jc = (int)ca[i] * nbb + (int)cb[i];\n"
            "            { const int o = (int)yp[i]; atomicAdd(&hist[(jc << (kb - 1)) + (o >> 1)], (o & 1) ? 0x10000u : 1u); }"
        ),
        (
            "const int jc = (int)ca[i] * nbb + (int)cb[i];\n"
            "            { const int o = (int)yp[i]; atomicAdd(&hist[(jc << (kb - 1)) + ((o >> 1) ^ (jc & wmask))], (o & 1) ? 0x10000u : 1u); }"
        ),
        1,
    ),
    (
        "hist[c * words + o] += hist[c * words + (o | (1 << qq))];",
        "const int sw = c & wmask;\n                hist[c * words + (o ^ sw)] += hist[c * words + ((o | (1 << qq)) ^ sw)];",
        1,
    ),
    (
        "const int fxc = (int)(hist[ci * words] & 0xffffu);",
        "const int sw = ci & wmask;\n                const int fxc = (int)(hist[ci * words + sw] & 0xffffu);",
        1,
    ),
    (
        "const int h1 = (q == 0) ? (int)(hist[ci * words] >> 16) : (int)(hist[ci * words + (1 << (q - 1))] & 0xffffu);",
        "const int h1 = (q == 0) ? (int)(hist[ci * words + sw] >> 16) : (int)(hist[ci * words + ((1 << (q - 1)) ^ sw)] & 0xffffu);",
        1,
    ),
):
    if _SRC_LUT16S.count(_old) != _times:
        raise RuntimeError(f"the swizzled-counter edit no longer matches the kernel source: {_old!r}")
    _SRC_LUT16S = _SRC_LUT16S.replace(_old, _new)
del _old, _new, _times

#: Rows below which the 16-bit counters cannot overflow (a cell count is at most the row count).
COUNTERS16_MAX_ROWS = 65_535

# The largest bin count of each column of the padded column-major code bytes: a cell of a pair holds at most min(largest bin of a, largest bin of b) rows, so a pair
# whose bound is at most COUNTERS16_MAX_ROWS takes the 16-bit form above that many rows too (exact: no half-word can carry). One block a column, one private
# 256-bin histogram per warp, 16 rows a load; the padding bytes are zeros and are taken off bin 0 afterwards. A column of few bins puts a thread's own 16 bytes
# on the same shared word one after another (nvprof at 2 bins: 16.5 GB/s, 89 percent of the stalls execution dependency and "other", issue slots 5 percent),
# so the codes below R are counted in registers with an exact zero-byte count of ``word ^ (v * 0x01010101)`` and only the others take an atomic; R is picked per
# column from its bin count (block-uniform). 1000 columns x 100000 rows, GTX 1050 Ti, min of 7: R = 0 / 2 / 4 / 8 / 16 at 2 bins 5.68 / 1.13 / 1.14 / 1.30 / 1.83 ms,
# at 8 bins 2.40 / 2.28 / 2.17 / 1.42 / 1.81 ms, at 32 bins 1.33 / 1.45 / 1.57 / 1.90 / 2.46 ms; 9 to 11 bins 2.07 to 2.21 ms with atomics, 1.86 with R = 16,
# 1.58 to 1.61 with R = 11; from 12 bins atomics win (1.89 / 1.78 ms at 12 / 14 bins, 1.84 / 1.86 with R = 16). The tiers keep 2 to 32 bins within 1.15 to 1.91 ms.
# Rejected: 2 to 16 histogram copies a warp and 64 to 512 threads (1.40 to 3.54 ms at 32 bins against 1.26, no gain at 2 bins).
_SRC_MAX_COUNT = r"""
template <int R>
__device__ __forceinline__ void count_column(const uint4* __restrict__ c16, const long long n16, const int tid, const int nt, unsigned int* hw) {
    unsigned int reg[R > 0 ? R : 1];
#pragma unroll
    for (int v = 0; v < (R > 0 ? R : 1); ++v) reg[v] = 0u;
    for (long long g = tid; g < n16; g += nt) {
        const uint4 q = c16[g];
        const unsigned int w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int v = 0; v < R; ++v) {
                const unsigned int x = w[k] ^ (0x01010101u * (unsigned int)v);
                reg[v] += __popc(~(((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x | 0x7f7f7f7fu));
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) { const int c = (int)((w[k] >> (8 * u)) & 0xffu); if (c >= R) atomicAdd(&hw[c], 1u); }
        }
    }
#pragma unroll
    for (int v = 0; v < R; ++v) if (reg[v]) atomicAdd(&hw[v], reg[v]);
}

extern "C" __global__
void column_max_count(const unsigned char* __restrict__ cols, const int* __restrict__ nbins, const long long n, const long long stride, int* __restrict__ out) {
    extern __shared__ unsigned int h[];
    const int tid = threadIdx.x, nt = blockDim.x, warp = tid >> 5, n_warps = nt >> 5;
    for (int i = tid; i < 256 * n_warps; i += nt) h[i] = 0u;
    __syncthreads();
    unsigned int* hw = h + 256 * warp;
    const uint4* c16 = (const uint4*)(cols + (long long)blockIdx.x * stride);
    const long long n16 = stride >> 4;
    const int nb = nbins[blockIdx.x];
    if (nb <= 2) count_column<2>(c16, n16, tid, nt, hw);
    else if (nb <= 8) count_column<8>(c16, n16, tid, nt, hw);
    else if (nb <= 11) count_column<11>(c16, n16, tid, nt, hw);
    else count_column<0>(c16, n16, tid, nt, hw);
    __syncthreads();
    __shared__ unsigned int best[32];
    unsigned int m = 0u;
    for (int bin = tid; bin < 256; bin += nt) {
        unsigned int s = 0u;
        for (int q = 0; q < n_warps; ++q) s += h[256 * q + bin];
        if (bin == 0) s -= (unsigned int)(stride - n);
        m = s > m ? s : m;
    }
    for (int off = 16; off > 0; off >>= 1) { const unsigned int o = __shfl_down_sync(0xffffffffu, m, off); m = o > m ? o : m; }
    if ((tid & 31) == 0) best[warp] = m;
    __syncthreads();
    if (tid == 0) {
        unsigned int r = 0u;
        for (int q = 0; q < n_warps; ++q) r = best[q] > r ? best[q] : r;
        out[blockIdx.x] = (int)r;
    }
}
"""
_MAX_COUNT_THREADS = 256
_KERNEL: Any = None
_KERNEL_LUT: Any = None
_KERNEL_LUT16: Any = None
_KERNEL_LUT16S: Any = None
_KERNELS_WARP: dict = {}
_KERNEL_MAX_COUNT: Any = None
_KERNEL_LOCK = threading.Lock()


def column_max_counts(cp: Any, d_cols: Any, n: int, d_nb: Any) -> np.ndarray:
    """``(n_columns,)`` int64: the largest bin count over the first ``n`` rows of each row of the ``(n_columns, stride)`` uint8 device matrix ``d_cols`` (zero-padded past ``n``).

    ``d_nb`` is the int32 bin count of each column on the device: it only picks how the low codes are counted, so a code at or past it is still counted exactly.
    """
    global _KERNEL_MAX_COUNT
    with _KERNEL_LOCK:
        if _KERNEL_MAX_COUNT is None:
            _KERNEL_MAX_COUNT = cp.RawModule(code=_SRC_MAX_COUNT).get_function("column_max_count")
        kern = _KERNEL_MAX_COUNT
    k, stride = int(d_cols.shape[0]), int(d_cols.shape[1])
    out = cp.empty(k, dtype=cp.int32)
    if k:
        kern((k,), (_MAX_COUNT_THREADS,), (d_cols, d_nb, np.int64(n), np.int64(stride), out), shared_mem=256 * 4 * (_MAX_COUNT_THREADS // 32))  # launch-ok: one thread per code value (256) merges the per-warp histograms in one pass
    return np.asarray(cp.asnumpy(out), dtype=np.int64)


def counters16_pairs(cp: Any, d_cols: Any, d_nb: Any, n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``(n_pairs,)`` bool: the pairs ``(a, b)`` (rows of ``d_cols``) whose cells cannot pass ``COUNTERS16_MAX_ROWS`` rows, so the 16-bit form counts them exactly.

    Every pair below the row limit; above it the pairs whose smaller operand's largest bin holds at most that many rows (a quantile code of 2 bins or more at 100000 rows);
    none when the table form or the 16-bit form is switched off.
    """
    if not (lut_enabled() and os.environ.get("MLFRAME_PAIR_PERM_COUNTERS16", "1").strip() != "0"):
        return np.zeros(a.shape[0], dtype=bool)
    if counters16_enabled(n):
        return np.ones(a.shape[0], dtype=bool)
    top = column_max_counts(cp, d_cols, n, d_nb)
    return np.asarray(np.minimum(top[a], top[b]) <= COUNTERS16_MAX_ROWS)


def warp_enabled() -> bool:
    """The warp-transform kernel (version 4) for 32-bit counters, on unless ``MLFRAME_PAIR_PERM_WARP=0`` (version 2 then runs)."""
    return os.environ.get("MLFRAME_PAIR_PERM_WARP", "1").strip() != "0"


def _kernel_warp(cp: Any, kb: int) -> Any:
    """The version-4 kernel compiled for ``kb`` permutations a pass, built once per process and ``kb``."""
    with _KERNEL_LOCK:
        kern = _KERNELS_WARP.get(kb)
        if kern is None:
            kern = _KERNELS_WARP[kb] = cp.RawModule(code="#define KB %d\n" % kb + _SRC_WARP).get_function("pair_mi_perm_bin_warp")
        return kern


def lut_enabled() -> bool:
    """On unless ``MLFRAME_PAIR_PERM_LUT=0`` (the logarithm kernel then runs, as before)."""
    return os.environ.get("MLFRAME_PAIR_PERM_LUT", "1").strip() != "0"


def _kernel_lut(cp: Any) -> Any:
    """The compiled table-form kernel, built once per process."""
    global _KERNEL_LUT
    with _KERNEL_LOCK:
        if _KERNEL_LUT is None:
            _KERNEL_LUT = cp.RawModule(code=_SRC_LUT).get_function("pair_mi_perm_bin")
        return _KERNEL_LUT


@functools.lru_cache(maxsize=4)
def _xlogx_host(n: int) -> np.ndarray:
    """``c ln c`` for ``c = 0 .. n`` (zero at 0), double precision."""
    c = np.arange(n + 1, dtype=np.float64)  # Intentional float64: the table's sums are accumulated in double precision
    out = np.zeros(n + 1, dtype=np.float64)  # Intentional float64: the table's sums are accumulated in double precision
    out[1:] = c[1:] * np.log(c[1:])
    out.setflags(write=False)
    return out


def counters16_enabled(n: int) -> bool:
    """The 16-bit-counter form for ``n`` rows: below ``COUNTERS16_MAX_ROWS`` unless ``MLFRAME_PAIR_PERM_COUNTERS16=0``."""
    return int(n) <= COUNTERS16_MAX_ROWS and os.environ.get("MLFRAME_PAIR_PERM_COUNTERS16", "1").strip() != "0"


def _kernel_lut16(cp: Any) -> Any:
    """The compiled 16-bit-counter table-form kernel, built once per process."""
    global _KERNEL_LUT16
    with _KERNEL_LOCK:
        if _KERNEL_LUT16 is None:
            _KERNEL_LUT16 = cp.RawModule(code=_SRC_LUT16).get_function("pair_mi_perm_bin")
        return _KERNEL_LUT16


def lut16_swizzle_enabled() -> bool:
    """Version 5 (the swizzled 16-bit form) for the 16-bit pairs, on unless ``MLFRAME_PAIR_PERM_LUT16_SWIZZLE=0`` (version 3 then runs)."""
    return os.environ.get("MLFRAME_PAIR_PERM_LUT16_SWIZZLE", "1").strip() != "0"


def _kernel_lut16s(cp: Any) -> Any:
    """The compiled version-5 kernel, built once per process."""
    global _KERNEL_LUT16S
    with _KERNEL_LOCK:
        if _KERNEL_LUT16S is None:
            _KERNEL_LUT16S = cp.RawModule(code=_SRC_LUT16S).get_function("pair_mi_perm_bin")
        return _KERNEL_LUT16S


def perms_per_pass16(joint: "np.ndarray | int", k: int) -> "np.ndarray | int":
    """``perms_per_pass`` for 2-byte counters: the largest ``kb`` whose ``joint << kb`` half-words fit the shared budget."""
    j = np.asarray(joint, dtype=np.int64)
    best = np.zeros(j.shape, dtype=np.int64)
    for kb in range(1, min(MAX_PERMS_PER_PASS, max(1, int(k))) + 1):
        best = np.where((j << kb) * 2 <= SHARED_BUDGET_BYTES, kb, best)
    return int(best) if np.ndim(joint) == 0 else best


def _kernel(cp: Any) -> Any:
    """The compiled kernel, built once per process."""
    global _KERNEL
    with _KERNEL_LOCK:
        if _KERNEL is None:
            _KERNEL = cp.RawModule(code=_SRC).get_function("pair_mi_perm_bin")
        return _KERNEL


def perms_per_pass(joint: "np.ndarray | int", k: int) -> "np.ndarray | int":
    """The largest ``kb`` in ``1 .. min(8, k)`` whose outcome table (``joint << kb`` counters) fits the shared budget, for one joint cardinality or an array of them (0 where not even ``kb = 1`` fits)."""
    j = np.asarray(joint, dtype=np.int64)
    best = np.zeros(j.shape, dtype=np.int64)
    for kb in range(1, min(MAX_PERMS_PER_PASS, max(1, int(k))) + 1):
        best = np.where((j << kb) * 4 <= SHARED_BUDGET_BYTES, kb, best)
    return int(best) if np.ndim(joint) == 0 else best


def balanced_perms_per_pass(kb_max: "np.ndarray | int", k: int) -> "np.ndarray | int":
    """The smallest ``kb`` that keeps the pass count of ``kb_max`` permutations a pass for ``k`` permutations (``ceil(k / ceil(k / kb_max))``; 0 stays 0).

    A pass reads every row whatever its permutation count, so the passes set the cost and a wider ``kb`` with the same passes only grows the shared table: for K = 25 and 12 x 12 bins
    the largest fit is 6 (passes of 6, 6, 6, 6, 1) and builds the warp kernel with one block of 48 registers an SM, where 5 (five passes of 5) keeps 32 registers and two blocks:
    403.8 ms against 561.3 ms for 44850 pairs at 100000 rows on a GTX 1050 Ti. The counts are the same; the MI differs by the grouping of the warp partial sums (2e-15).
    """
    kb = np.asarray(kb_max, dtype=np.int64)
    passes = -(-int(k) // np.maximum(kb, 1))
    out = np.where(kb > 0, -(-int(k) // passes), 0)
    return int(out) if np.ndim(kb_max) == 0 else out


def pack_planes(y_perms: np.ndarray, kb: int, stride: int) -> np.ndarray:
    """``(passes, stride)`` uint8: bit q of row i of plane p is the class (0 or 1) of row i under permutation ``p * kb + q``; the rows past the data are zero."""
    k_total, n = y_perms.shape
    out = np.zeros((-(-k_total // kb), stride), dtype=np.uint8)
    for k in range(k_total):
        out[k // kb, :n] |= np.asarray(y_perms[k], dtype=np.uint8) << np.uint8(k % kb)
    return out


def _padded_columns_on_device(cp: Any, factors_data: np.ndarray, columns: np.ndarray, stride: int) -> Any:
    """The ``(len(columns), stride)`` uint8 matrix ``gather_columns_cm(factors_data, columns, pad_to=ROW_ALIGN)`` builds on the host, made on the device from the resident copy of the row-major byte matrix ``factors_data``
    (zero-padded rows); ``None`` when the cache does not hold that matrix or it is not made of bytes."""
    from ._fe_resident_operands import resident_cached

    if factors_data.ndim != 2 or factors_data.dtype not in (np.dtype(np.int8), np.dtype(np.uint8)):
        return None
    whole = resident_cached(factors_data)
    if whole is None:
        return None
    n = int(factors_data.shape[0])
    rows = whole.view(cp.uint8)
    out = cp.zeros((int(columns.shape[0]), stride), dtype=cp.uint8)
    step = max(1, (64 << 20) // max(1, n))  # about 64 MB of gathered columns at a time on top of the result
    for j0 in range(0, int(columns.shape[0]), step):
        out[j0 : j0 + step, :n] = rows[:, cp.asarray(columns[j0 : j0 + step])].T
    return out


def launch_pairs_binary(
    cp: Any,
    factors_data: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    nb: np.ndarray,
    y_perms: np.ndarray,
    freqs_y: np.ndarray,
    cap: int,
    columns: "np.ndarray | None" = None,
    maxima_only: bool = False,
    pair_bias: "np.ndarray | None" = None,
) -> np.ndarray:
    """The ``(K, n_pairs)`` plug-in joint MI of every pair against each of the K permuted binary targets (zeros for a pair whose joint cardinality exceeds ``cap``).

    ``a`` and ``b`` index into ``columns`` (the columns of ``factors_data`` that go up; ``None`` is every column), ``nb`` is the bin count of each of them. The pairs are grouped by their ``kb`` and launched one group at a time.

    ``maxima_only`` returns the ``(K,)`` maximum over the pairs of ``MI - pair_bias`` (``pair_bias`` is one value per pair, ``None`` is zero) taken on the device: K numbers cross the bus instead of the matrix.
    """
    n = int(factors_data.shape[0])
    k_total, n_pairs = int(y_perms.shape[0]), int(a.shape[0])
    stride = -(-n // ROW_ALIGN) * ROW_ALIGN
    nb64 = np.asarray(nb, dtype=np.int64)
    joint = nb64[a] * nb64[b]
    valid = (nb64[a] > 0) & (nb64[b] > 0) & (nb64[b] <= cap // 2) & (nb64[a] <= cap // np.maximum(nb64[b] * 2, 1))
    used = np.arange(factors_data.shape[1]) if columns is None else np.ascontiguousarray(columns, dtype=np.int64)
    padded = gather_columns_cm(factors_data, used, pad_to=ROW_ALIGN)
    # the bytes the conditional max-T gate pads: one device copy for both, built from the resident row-major code matrix when another stage kept it there (no second crossing of the bus)
    d_cols = resident_if_room(padded, "padded_code_bytes", derive=lambda: _padded_columns_on_device(cp, factors_data, used, int(padded.shape[1])))
    d_nb = cp.asarray(nb64.astype(np.int32))
    narrow = counters16_pairs(cp, d_cols, d_nb, n, a, b)  # the pairs the 16-bit form counts exactly; the others keep 4-byte counters
    joint_ok = np.where(valid, joint, 1)
    kb_of = np.where(valid, balanced_perms_per_pass(np.where(narrow, perms_per_pass16(joint_ok, k_total), perms_per_pass(joint_ok, k_total)), k_total), 1)
    if int(kb_of.min(initial=1)) < 1:
        raise ValueError("a pair joint table does not fit the shared memory of the outcome-code kernel")
    d_fy = cp.asarray(np.ascontiguousarray(freqs_y, dtype=np.float64))  # Intentional float64: frequency vector of the MI formula (kernel contract double*)
    use_lut = lut_enabled()
    use_warp = use_lut and warp_enabled()
    if use_lut:
        d_fy = cp.asarray(_xlogx_host(n))  # the kernel reads the table of c ln c where the logarithm kernel reads the class frequencies
    out = np.zeros((k_total, n_pairs), dtype=np.float64)  # Intentional float64: MI matrix returned to the host (kernel contract double*)
    best = None  # the running (K,) device maximum of ``maxima_only``
    group_of = kb_of * 2 + narrow  # one launch per (permutations a pass, counter width)
    for key in np.unique(group_of).tolist():
        kb, use16 = key >> 1, bool(key & 1)
        pick = np.flatnonzero(group_of == key)
        shared = (int(joint[pick][valid[pick]].max(initial=1)) << int(kb)) * (2 if use16 else 4)
        d_planes = cp.asarray(pack_planes(y_perms, int(kb), stride))
        d_a, d_b = cp.asarray(np.ascontiguousarray(a[pick], dtype=np.int64)), cp.asarray(np.ascontiguousarray(b[pick], dtype=np.int64))
        d_out = cp.empty((k_total, pick.shape[0]), dtype=cp.float64)  # Intentional float64: MI output buffer (kernel contract double*)
        if use16:
            kernel = _kernel_lut16s(cp) if lut16_swizzle_enabled() else _kernel_lut16(cp)
        elif use_warp:
            kernel = _kernel_warp(cp, int(kb))
        else:
            kernel = _kernel_lut(cp) if use_lut else _kernel(cp)
        threads = block_size_for(kernel, dyn_smem=shared, work_items=max(1, n // ROW_ALIGN), max_width=1024)
        kernel(
            (int(pick.shape[0]),),
            (threads,),
            (d_cols, d_a, d_b, d_nb, d_planes, d_fy, np.int64(n), np.int64(stride), np.int32(pick.shape[0]), np.int32(k_total), np.int32(kb), np.int64(cap), np.float64(1.0 / n), d_out),  # Intentional float64: scalar of a double-typed kernel parameter
            shared_mem=shared,
        )
        if maxima_only:
            if pair_bias is not None:
                d_out -= cp.asarray(np.ascontiguousarray(pair_bias[pick], dtype=np.float64))[None, :]  # Intentional float64: the statistic is the host's float64 difference
            part = d_out.max(axis=1)
            best = part if best is None else cp.maximum(best, part)
        else:
            out[:, pick] = cp.asnumpy(d_out)
    if maxima_only:
        return np.asarray(cp.asnumpy(best), dtype=np.float64)  # Intentional float64: statistic vector
    return out
