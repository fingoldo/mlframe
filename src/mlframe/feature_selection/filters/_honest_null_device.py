"""Device honest null of the plain-MDLP binning: the root split of every (permutation, column) on the GPU, the rest on the host.

``honest_null_columns_bycol`` re-runs the supervised cut search of every continuous column on every permuted target (250 columns x 999 permutations = 250 000 searches of 50 000 rows in a
conjunction fit, about 95 s). Under a permuted target the root split is accepted only with probability close to the test level, and when it is not accepted the column keeps its target-free
fallback edges: its codes do not depend on the permutation at all, so its MI against the permuted target is a plain count-table MI of fixed codes. The pipeline here is therefore

1. one kernel scans the sorted column against each permuted target (one thread per column x permutation) and returns the best split's gain, its index and the number of candidate cut points,
   exactly the quantities ``_mdlp_best_split_inc_njit`` and ``_count_candidates_njit`` produce;
2. the analytic significance test of the root (``_analytic_p_value`` x candidates < alpha) marks the few (column, permutation) pairs whose root split is accepted;
3. the MI of every pair is taken from the fixed fallback codes with the bit-set count kernel (``_family_maxt_cuda_bits``);
4. the accepted pairs, and only those, are redone with the host cut search.

Applies where the root is decided analytically (``n >= analytic_min_n`` and enough rows per cell), the target has at most 16 classes and the codes at most 32 bins; otherwise the caller uses
the host kernel.
"""

from __future__ import annotations

import logging
from time import perf_counter
import math
import threading
import weakref
from typing import Any

import numpy as np

from mlframe._numba_parallel_guard import parallel_kernel_entry
from numba import njit, prange

from ._mdlp_honest_bycol_njit import _cuts_tie_free
from ._numba_utils_mdlp_weighted import mdlp_weighted_cuts_presorted_tab
from ._numba_utils import _codes_at_rows
from ._mdlp_honest_njit import _analytic_p_value, _mdlp_cuts_presorted, _mi_codes, _n_unique_codes, _supervised_edges
from ._kernel_types import render
from ._fe_family_timing import record_fe_family_wall
from mlframe.utils.log_throttle import log_throttle
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

MAX_CLASSES = 16
MAX_BINS = 32
XLOGX_TABLE_SIZE = 32768  # the host kernel's table size: larger counts take k * log(k) directly

_SOURCE = render(r"""
extern "C" __global__ void root_split_stats(const int* __restrict__ order, const unsigned char* __restrict__ tie, const signed char* __restrict__ ylab,
                                            const {ACC}* __restrict__ tab, const long long* __restrict__ ctot, const int K, const int n, const int B,
                                            const int Kc, const int min_split, const {ACC} h_full, {ACC}* __restrict__ out_gain, int* __restrict__ out_ncand,
                                            int* __restrict__ out_idx) {
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= (long long)B * Kc) return;
    const int j = (int)(idx / B);
    const int b = (int)(idx - (long long)j * B);
    const int* ord = order + (long long)j * n;
    const unsigned char* tj = tie + (long long)j * n;
    long long cl[16], cr[16];
    for (int c = 0; c < K; ++c) { cl[c] = 0; cr[c] = ctot[c]; }
    {ACC} s_left = 0.0, s_right = 0.0;
    for (int c = 0; c < K; ++c) { const long long v = cr[c]; s_right += (v < 32768) ? tab[v] : ({ACC})v * log(({ACC})v); }
    const {ACC} n_f = ({ACC})n;
    {ACC} best_gain = -1e300;
    int best_idx = -1, ncand = 0;
    for (int i = 0; i < n - 1; ++i) {
        const int yi = ylab[(long long)ord[i] * B + b];
        const long long c_l = cl[yi], c_r = cr[yi];
        s_left += ((c_l + 1 < 32768) ? tab[c_l + 1] : ({ACC})(c_l + 1) * log(({ACC})(c_l + 1))) - ((c_l < 32768) ? tab[c_l] : ({ACC})c_l * log(({ACC})c_l));
        s_right += ((c_r - 1 < 32768) ? tab[c_r - 1] : ({ACC})(c_r - 1) * log(({ACC})(c_r - 1))) - ((c_r < 32768) ? tab[c_r] : ({ACC})c_r * log(({ACC})c_r));
        cl[yi] = c_l + 1;
        cr[yi] = c_r - 1;
        const int n_l = i + 1, n_r = n - n_l;
        if (n_l < min_split || n_r < min_split) continue;
        if (yi == (int)ylab[(long long)ord[i + 1] * B + b]) continue;
        if (tj[i]) continue;
        ++ncand;
        const {ACC} xl_l = (n_l < 32768) ? tab[n_l] : ({ACC})n_l * log(({ACC})n_l);
        const {ACC} xl_r = (n_r < 32768) ? tab[n_r] : ({ACC})n_r * log(({ACC})n_r);
        const {ACC} gain = h_full - (xl_l - s_left + xl_r - s_right) / n_f;
        if (gain > best_gain) { best_gain = gain; best_idx = i; }
    }
    out_gain[idx] = best_gain;
    out_ncand[idx] = ncand;
    out_idx[idx] = best_idx;
}
""", real=np.float32)

_SOURCE_V2 = render(r"""
extern "C" __global__ void root_split_stats_v2(const int* __restrict__ order, const unsigned char* __restrict__ tie, const signed char* __restrict__ ylab,
                                            const {ACC}* __restrict__ tab, const long long* __restrict__ ctot, const int K, const int n, const int B,
                                            const int Kc, const int min_split, const {ACC} h_full, {ACC}* __restrict__ out_gain, int* __restrict__ out_ncand,
                                            int* __restrict__ out_idx) {
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= (long long)B * Kc) return;
    const int j = (int)(idx / B);
    const int b = (int)(idx - (long long)j * B);
    const int* ord = order + (long long)j * n;
    const unsigned char* tj = tie + (long long)j * n;
    long long cl[16], cr[16];
    for (int c = 0; c < K; ++c) { cl[c] = 0; cr[c] = ctot[c]; }
    {ACC} s_left = 0.0, s_right = 0.0;
    for (int c = 0; c < K; ++c) { const long long v = cr[c]; s_right += (v < 32768) ? tab[v] : ({ACC})v * log(({ACC})v); }
    const {ACC} n_f = ({ACC})n;
    {ACC} best_gain = -1e300;
    int best_idx = -1, ncand = 0;
    // The label of row i + 1 is both the boundary test of step i and the label of step i + 1: it is read once, one step ahead, so the dependent
    // ord -> ylab load chain is off the critical path of the count / table updates. The arithmetic is unchanged.
    int ycur = ylab[(long long)ord[0] * B + b];
    for (int i = 0; i < n - 1; ++i) {
        const int yi = ycur;
        ycur = ylab[(long long)ord[i + 1] * B + b];
        const long long c_l = cl[yi], c_r = cr[yi];
        s_left += ((c_l + 1 < 32768) ? tab[c_l + 1] : ({ACC})(c_l + 1) * log(({ACC})(c_l + 1))) - ((c_l < 32768) ? tab[c_l] : ({ACC})c_l * log(({ACC})c_l));
        s_right += ((c_r - 1 < 32768) ? tab[c_r - 1] : ({ACC})(c_r - 1) * log(({ACC})(c_r - 1))) - ((c_r < 32768) ? tab[c_r] : ({ACC})c_r * log(({ACC})c_r));
        cl[yi] = c_l + 1;
        cr[yi] = c_r - 1;
        const int n_l = i + 1, n_r = n - n_l;
        if (n_l < min_split || n_r < min_split) continue;
        if (yi == ycur) continue;
        if (tj[i]) continue;
        ++ncand;
        const {ACC} xl_l = (n_l < 32768) ? tab[n_l] : ({ACC})n_l * log(({ACC})n_l);
        const {ACC} xl_r = (n_r < 32768) ? tab[n_r] : ({ACC})n_r * log(({ACC})n_r);
        const {ACC} gain = h_full - (xl_l - s_left + xl_r - s_right) / n_f;
        if (gain > best_gain) { best_gain = gain; best_idx = i; }
    }
    out_gain[idx] = best_gain;
    out_ncand[idx] = ncand;
    out_idx[idx] = best_idx;
}
""", real=np.float32)


_kernel = None


def kernel_v1(cp: Any, real: Any = None) -> Any:
    """``root_split_stats`` (the original source, no fused multiply-add); compile point of the getter and of the register-pressure registry."""
    return cp.RawKernel(_SOURCE, "root_split_stats", options=("--fmad=false",))


def kernel_v2(cp: Any, real: Any = None) -> Any:
    """``root_split_stats_v2`` (the look-ahead source, the default); registry factory."""
    return cp.RawKernel(_SOURCE_V2, "root_split_stats_v2", options=("--fmad=false",))


def kernel_k2(cp: Any, real: Any = None) -> Any:
    """``root_split_stats_k2`` (no fused multiply-add); registry factory."""
    return cp.RawKernel(_SOURCE_K2, "root_split_stats_k2", options=("--fmad=false",))


def _get_kernel(cp):
    """Compile the root-split kernel once per process (no fused multiply-add: the gains must round as the host's).

    The default is the look-ahead version (``_SOURCE_V2``, same arithmetic, the next row's label read one step early); ``MLFRAME_HONEST_ROOT_SPLIT_V2=0`` selects the original ``_SOURCE``.
    """
    global _kernel
    if _kernel is None:
        import os

        if os.environ.get("MLFRAME_HONEST_ROOT_SPLIT_V2", "1") == "0":
            _kernel = kernel_v1(cp)
        else:
            _kernel = kernel_v2(cp)
    return _kernel


_SOURCE_K2 = render(r"""
#define XL(v) (((v) < 32768) ? tab[(v)] : ({ACC})(v) * log(({ACC})(v)))
// n * binary entropy of a side with m rows of which c are class 1: m ln m - c ln c - (m - c) ln(m - c), evaluated as m * h(c / m) so every term stays below n ln 2
#define ENT2(m, c) (((c) > 0.f && (c) < (m)) ? -((c) * __logf((c) / (m)) + ((m) - (c)) * __logf(((m) - (c)) / (m))) : 0.f)
// Two passes over the sorted rows. Pass 1 scores every candidate cut with the float32 entropy sums (no {ACC} arithmetic: the device has 1/32 {ACC} throughput, and the scan was bound
// by the dependency chain of the {ACC} additions) and keeps the smallest. Pass 2 evaluates the exact {ACC} gain only for the candidates whose {REAL} score is within the {REAL} error
// bound (0.5 nats of row-weighted entropy; the {REAL} error of one score is about 0.02 at 50 000 rows) of that minimum, with the host kernel's tie rule (the first strictly greater gain wins).
extern "C" __global__ void root_split_stats_k2(const int* __restrict__ order, const unsigned char* __restrict__ tie, const unsigned char* __restrict__ ybits,
                                               const {ACC}* __restrict__ tab, const long long* __restrict__ ctot, const int n, const int B,
                                               const int Kc, const int min_split, const {ACC} h_full, const int words, {ACC}* __restrict__ out_gain,
                                               int* __restrict__ out_ncand, int* __restrict__ out_idx) {
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= (long long)B * Kc) return;
    const int j = (int)(idx / B);
    const int b = (int)(idx - (long long)j * B);
    const int* ord = order + (long long)j * n;
    const unsigned char* tj = tie + (long long)j * n;
    const unsigned int* yb = (const unsigned int*)ybits;
    const {ACC} n_f = ({ACC})n;
    const int TILE = 8;
    int ybuf[TILE + 1];
    {REAL} w_min = 3.0e38f;
    int ncand = 0;
    for (int pass = 0; pass < 2; ++pass) {
        long long l0 = 0, l1 = 0, r0 = ctot[0], r1 = ctot[1];
        {ACC} best_gain = -1e300;
        int best_idx = -1;
        for (int i0 = 0; i0 < n - 1; i0 += TILE) {
            const int cnt = min(TILE + 1, n - i0);
#pragma unroll
            for (int t = 0; t < TILE + 1; ++t) {
                if (t < cnt) { const int pos = ord[i0 + t]; ybuf[t] = (yb[(long long)(pos >> 5) * B + b] >> (pos & 31)) & 1; }
            }
            for (int t = 0; t < TILE && i0 + t < n - 1; ++t) {
                const int i = i0 + t;
                const int yi = ybuf[t];
                if (yi) { ++l1; --r1; } else { ++l0; --r0; }
                const int n_l = i + 1, n_r = n - n_l;
                if (n_l >= min_split && n_r >= min_split && yi != ybuf[t + 1] && !tj[i]) {
                    const {REAL} w_f = ENT2(({REAL})n_l, ({REAL})l1) + ENT2(({REAL})n_r, ({REAL})r1);
                    if (pass == 0) {
                        ++ncand;
                        if (w_f < w_min) w_min = w_f;
                    } else if (w_f <= w_min + 0.5f) {
                        const {ACC} gain = h_full - (XL(n_l) - (XL(l0) + XL(l1)) + XL(n_r) - (XL(r0) + XL(r1))) / n_f;
                        if (gain > best_gain) { best_gain = gain; best_idx = i; }
                    }
                }
            }
        }
        if (pass == 1) {
            out_gain[idx] = best_gain;
            out_ncand[idx] = ncand;
            out_idx[idx] = best_idx;
        }
    }
}
""", real=np.float32)

# bench-attempt-rejected (2026-11-01, GTX 1050 Ti, 60 columns x 200 permutations x 100000 rows, 559 ms): tile sizes 4 / 16 / 32 (570 / 581 / 730 ms) and block sizes 64 / 256 / 512 (562 / 550 / 553 ms), outputs
# identical. The kernel does ~2.1 G scan steps per second whatever the tiling: it is bound by the random gather of label bits (the (words, permutations) table is 2.5 MB against a 1 MB L2), not by
# occupancy or the prefetch depth. A leaner version needs the labels in sorted order without a per-step gather, which costs the same gather once per (column, permutation).
# Cost split of the 568 ms (variants with the term removed, outputs wrong, timing only): entropy arithmetic ~100 ms (18%), label-bit gather ~295 ms (52%), loop skeleton ~172 ms (30%). Running the permutations in
# chunks so each launch's label table fits the 1 MB L2 did not help (chunks of 200 / 100 / 50 / 25 permutations: 594 / 571 / 810 / 1461 ms): the cost is the 37.5 M random line fetches, not L2 capacity.
_kernel_k2 = None


def _get_kernel_k2(cp):
    """Binary-target variant: class counts in registers, labels read as bits."""
    global _kernel_k2
    if _kernel_k2 is None:
        _kernel_k2 = kernel_k2(cp)
    return _kernel_k2


def _pack_bits(y_perm: np.ndarray) -> np.ndarray:
    """``(permutations, ceil(n / 32))`` uint32 rows of the 0 / 1 labels, bit ``i % 32`` of word ``i // 32``."""
    b_count, n = int(y_perm.shape[0]), int(y_perm.shape[1])
    words = (n + 31) // 32
    out = np.empty((b_count, words), dtype=np.uint32)
    # the rows are packed a block at a time: the boolean mask, its uint8 copy and the padded copy of the whole matrix were three (permutations, n) arrays at once
    # (1.5 GB for 500 permutations of a million rows)
    step = max(1, (64 << 20) // max(1, words * 32))
    for r in range(0, b_count, step):
        block = y_perm[r : r + step]
        buf = np.zeros((block.shape[0], words * 32), dtype=np.uint8)
        buf[:, :n] = block == 1
        out[r : r + step] = np.packbits(buf, axis=1, bitorder="little").view(np.uint32)
    return out  # (permutations, words)


@njit(cache=True, parallel=True, nogil=True)
def _count_ones_rows(y_perm: np.ndarray) -> np.ndarray:
    """Number of entries equal to 1 in every row of ``y_perm`` (int64), one parallel task per row and no boolean copy of the matrix."""
    out = np.zeros(y_perm.shape[0], dtype=np.int64)
    for b in prange(y_perm.shape[0]):
        c = 0
        for i in range(y_perm.shape[1]):
            if y_perm[b, i] == 1:
                c += 1
        out[b] = c
    return out


def label_one_counts(y_perm: np.ndarray) -> np.ndarray:
    """``(y_perm == 1).sum(axis=1)``: the number of label-1 rows of every permutation, by the parallel kernel for an integer matrix (4 ms at 999 x 100000, where the numpy form
    built a boolean copy of the whole matrix: 136 ms, once per block of columns and once more for row 0). Counted on every call - at 4 ms a stored vector is not worth the risk
    of answering for an array that was changed in place."""
    if y_perm.ndim == 2 and y_perm.dtype.kind in "iub":
        with parallel_kernel_entry():  # a prange kernel, reached from the column-block pool
            return np.asarray(_count_ones_rows(np.ascontiguousarray(y_perm)))
    return np.asarray((y_perm == 1).sum(axis=1))


_PACKED_LAST: "tuple[Any, np.ndarray] | None" = None
_PACKED_LOCK = threading.Lock()


def _pack_bits_cached(y_perm: np.ndarray) -> np.ndarray:
    """``_pack_bits(y_perm)`` for the labels of one honest-null call, packed once: every block of columns of the call hands the SAME permuted-label array to the accept kernels, and packing it
    (0.7 s for 500 permutations of a million rows, on one host thread while the device idles) used to repeat per block. One entry is kept (62 MB at that size), tied to the array object by a weak
    reference, so a recycled id can never return another call's bits. The returned array must not be modified."""
    global _PACKED_LAST
    with _PACKED_LOCK:
        last = _PACKED_LAST
        if last is not None and last[0]() is y_perm:
            return last[1]
    packed = _pack_bits(y_perm)
    try:
        ref: Any = weakref.ref(y_perm)
    except TypeError:  # an array view type that cannot be weakly referenced is not cached
        return packed
    with _PACKED_LOCK:
        _PACKED_LAST = (ref, packed)
    return packed


@njit(cache=True, parallel=True, nogil=True)
def _tie_flags(raw_cont: np.ndarray, order: np.ndarray) -> np.ndarray:
    """``(k, n)`` uint8: 1 where the value at sorted position ``i`` equals the one at ``i + 1``."""
    k = order.shape[0]
    n = order.shape[1]
    out = np.zeros((k, n), dtype=np.uint8)
    for j in prange(k):
        for i in range(n - 1):
            if raw_cont[order[j, i], j] == raw_cont[order[j, i + 1], j]:
                out[j, i] = 1
    return out


@njit(cache=True, parallel=True, nogil=True)
def _accepted(gain: np.ndarray, ncand: np.ndarray, idx: np.ndarray, n: int, n_classes: int, alpha: float) -> np.ndarray:
    """``(permutations, columns)`` bool: the root split is accepted by the analytic test (best gain positive, p-value x candidates below alpha)."""
    b_count = gain.shape[0]
    k = gain.shape[1]
    out = np.zeros((b_count, k), dtype=np.bool_)
    for b in prange(b_count):
        for j in range(k):
            g = gain[b, j]
            if idx[b, j] < 0 or g <= 0.0:
                continue
            p = min(1.0, _analytic_p_value(g, n, n_classes) * max(1, ncand[b, j]))
            out[b, j] = p < alpha
    return out


@njit(cache=True, parallel=True, nogil=True)
def _redo_accepted(
    raw_cont,
    order,
    tie_free,
    y_raw_perm,
    y_codes_perm,
    items_b,
    items_j,
    col_slot,
    n_classes_total,
    min_split_size,
    max_depth,
    alpha,
    n_permutations,
    seed,
    analytic_min_n,
    analytic_min_cell,
    q_fallback,
    q_fallback_len,
    q_refine,
    q_refine_len,
    eval_rows,
    plain,
    corrected,
    nan_cont,
):
    """Host cut search and MI for the listed (permutation, column) pairs, written into ``plain`` / ``corrected`` (the body of ``honest_null_columns_bycol`` for one pair)."""
    n = raw_cont.shape[0]
    m = eval_rows.shape[0]
    for t in prange(items_b.shape[0]):
        b = items_b[t]
        j = items_j[t]
        sj = col_slot[j]
        xsrt = np.empty(n, dtype=raw_cont.dtype)
        ysrt = np.empty(n, dtype=np.int64)
        col = np.empty(n, dtype=raw_cont.dtype)
        for i in range(n):
            xsrt[i] = raw_cont[order[sj, i], sj]
            ysrt[i] = y_raw_perm[b, order[sj, i]]
            col[i] = raw_cont[i, sj]
        if tie_free[sj]:
            cuts = _cuts_tie_free(xsrt, ysrt, n_classes_total, min_split_size, max_depth, alpha, n_permutations, seed, analytic_min_n, analytic_min_cell)
        else:
            cuts = _mdlp_cuts_presorted(xsrt, ysrt, n_classes_total, min_split_size, max_depth, alpha, n_permutations, seed, analytic_min_n, analytic_min_cell)
        final = _supervised_edges(col, cuts, q_fallback[j, : q_fallback_len[j]], q_refine[j, : q_refine_len[j]])
        xs = np.empty(m, dtype=np.int64)
        _codes_at_rows(col, eval_rows, final, xs)
        nb_reg = final.shape[0] + 1
        has_nan = False
        for i in range(n):
            if nan_cont[i, sj]:
                has_nan = True
                break
        if has_nan:
            for r in range(m):
                if nan_cont[eval_rows[r], sj]:
                    xs[r] = nb_reg
        ys = np.empty(m, dtype=np.int64)
        ny = 0
        for r in range(m):
            v = y_codes_perm[b, eval_rows[r]]
            ys[r] = v
            if v + 1 > ny:
                ny = v + 1
        seen = np.zeros(ny, dtype=np.bool_)
        for r in range(m):
            seen[ys[r]] = True
        ky = 0.0
        for c in range(ny):
            if seen[c]:
                ky += 1.0
        mi = _mi_codes(xs, nb_reg + 1 if has_nan else nb_reg, ys, ny)
        plain[b, j] = mi
        corrected[b, j] = mi - (float(_n_unique_codes(xs)) - 1.0) * (ky - 1.0) / (2.0 * m)


def _pair_groups(items_b: np.ndarray, items_j: np.ndarray) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """``(group_j, group_ptr, items_b)`` of ``_redo_accepted_by_column``: the (permutation, column) pairs ordered by column, a column's run cut into pieces of at most a quarter of an even share
    per worker, so a column accepted under many permutations does not keep one worker busy while the others wait."""
    import numba

    order = np.argsort(items_j, kind="stable")
    jj = np.asarray(items_j)[order].astype(np.int64)
    bb = np.ascontiguousarray(np.asarray(items_b)[order], dtype=np.int64)
    bounds = np.flatnonzero(np.diff(jj)) + 1
    starts = np.concatenate([[0], bounds]).astype(np.int64)
    ends = np.concatenate([bounds, [jj.size]]).astype(np.int64)
    cap = max(1, -(-int(jj.size) // (4 * max(1, int(numba.get_num_threads())))))
    group_j: list = []
    group_ptr: list = [0]
    for s_, e_ in zip(starts.tolist(), ends.tolist()):
        for c_ in range(s_, e_, cap):
            group_j.append(int(jj[s_]))
            group_ptr.append(min(e_, c_ + cap))
    return np.asarray(group_j, dtype=np.int64), np.asarray(group_ptr, dtype=np.int64), bb


@njit(cache=True, nogil=True)
def _sorted_column_of_slot(raw_cont: np.ndarray, order: np.ndarray, nan_cont: np.ndarray, sj: int) -> "tuple[np.ndarray, np.ndarray, bool]":
    """``(column, column in sort order, has a NaN row)`` of column slot ``sj`` of the row-major ``raw_cont``: the column gathered once, the sort order then reading it in cache instead of rows
    scattered over the whole matrix."""
    n = raw_cont.shape[0]
    col = np.empty(n, dtype=raw_cont.dtype)
    xsrt = np.empty(n, dtype=raw_cont.dtype)
    for i in range(n):
        col[i] = raw_cont[i, sj]
    for i in range(n):
        xsrt[i] = col[order[sj, i]]
    has_nan = False
    for i in range(n):
        if nan_cont[i, sj]:
            has_nan = True
            break
    return col, xsrt, has_nan


@njit(cache=True, nogil=True)
def _label_codes_at_rows(y_codes: np.ndarray, eval_rows: np.ndarray, ys: np.ndarray) -> "tuple[int, float]":
    """Fill ``ys`` with the label codes of ``eval_rows``; return ``(code count = largest code + 1, number of codes present)``."""
    m = eval_rows.shape[0]
    ny = 0
    for r in range(m):
        v = y_codes[eval_rows[r]]
        ys[r] = v
        ny = max(ny, v + 1)
    seen = np.zeros(ny, dtype=np.bool_)
    for r in range(m):
        seen[ys[r]] = True
    ky = 0.0
    for c in range(ny):
        if seen[c]:
            ky += 1.0
    return ny, ky


@njit(cache=True, parallel=True, nogil=True)
def _redo_accepted_by_column(
    raw_cont,
    order,
    y_raw_perm,
    y_codes_perm,
    group_j,
    group_ptr,
    items_b,
    col_slot,
    n_classes_total,
    min_split_size,
    max_depth,
    alpha,
    n_permutations,
    seed,
    analytic_min_n,
    analytic_min_cell,
    q_fallback,
    q_fallback_len,
    q_refine,
    q_refine_len,
    eval_rows,
    plain,
    corrected,
    nan_cont,
    log_tab,
):
    """``_redo_accepted`` with the pairs grouped by column (``items_b[group_ptr[g]:group_ptr[g + 1]]`` are the permutations of column ``group_j[g]``): the column and its sorted values are gathered
    once for all its permutations instead of once per pair (two strided passes over the row-major raw matrix and one through the sort order), and the cut search reads its logs from ``log_tab``
    (``mdlp_weighted_cuts_presorted_tab``, the same cuts). Tied and tie-free columns take the same weighted-cell search, as in ``_redo_accepted``."""
    n = raw_cont.shape[0]
    m = eval_rows.shape[0]
    for g in prange(group_j.shape[0]):
        j = group_j[g]
        sj = col_slot[j]
        col, xsrt, has_nan = _sorted_column_of_slot(raw_cont, order, nan_cont, sj)
        ysrt = np.empty(n, dtype=np.int64)
        xs = np.empty(m, dtype=np.int64)
        ys = np.empty(m, dtype=np.int64)
        for t in range(group_ptr[g], group_ptr[g + 1]):
            b = items_b[t]
            for i in range(n):
                ysrt[i] = y_raw_perm[b, order[sj, i]]
            cuts = mdlp_weighted_cuts_presorted_tab(xsrt, ysrt, n_classes_total, min_split_size, max_depth, alpha, n_permutations, seed, analytic_min_n, analytic_min_cell, log_tab, False)
            final = _supervised_edges(col, cuts, q_fallback[j, : q_fallback_len[j]], q_refine[j, : q_refine_len[j]])
            _codes_at_rows(col, eval_rows, final, xs)
            nb_reg = final.shape[0] + 1
            if has_nan:
                for r in range(m):
                    if nan_cont[eval_rows[r], sj]:
                        xs[r] = nb_reg
            ny, ky = _label_codes_at_rows(y_codes_perm[b], eval_rows, ys)
            mi = _mi_codes(xs, nb_reg + 1 if has_nan else nb_reg, ys, ny)
            plain[b, j] = mi
            corrected[b, j] = mi - (float(_n_unique_codes(xs)) - 1.0) * (ky - 1.0) / (2.0 * m)


#: Rows per tile of ``_fallback_codes_tiled``: the tile's rows of the row-major raw matrix (``k`` values each) stay in the L2 cache while every column reads them.
_FALLBACK_TILE = 256


@njit(cache=True, parallel=True, nogil=True)
def _nan_slots(nan_cont: np.ndarray) -> np.ndarray:
    """``out[s]``: column slot ``s`` of ``nan_cont`` has a NaN row (row tiles in parallel, one pass over the row-major mask)."""
    n, nc = nan_cont.shape
    tile = 4096
    n_tiles = (n + tile - 1) // tile
    flags = np.zeros((n_tiles, nc), dtype=np.bool_)
    for t in prange(n_tiles):
        for i in range(t * tile, min(n, (t + 1) * tile)):
            for s in range(nc):
                if nan_cont[i, s]:
                    flags[t, s] = True
    out = np.zeros(nc, dtype=np.bool_)
    for t in range(n_tiles):
        for s in range(nc):
            if flags[t, s]:
                out[s] = True
    return out


@njit(cache=True, parallel=True, nogil=True)
def _fallback_codes_tiled(raw_cont, is_cont, fixed_codes, fixed_nbins, col_slot, q_fallback, q_fallback_len, eval_rows, nan_cont):
    """``_fallback_codes`` over tiles of the evaluation rows instead of one column at a time: the row-major raw values, NaN mask and fixed codes are read a tile of rows at a time (the column walk
    touched one cache line per row and column, twice over the mask), the same codes, bin counts and occupied-bin counts."""
    k = is_cont.shape[0]
    m = eval_rows.shape[0]
    codes = np.zeros((k, m), dtype=np.int16)
    nx = np.ones(k, dtype=np.int64)
    kx = np.ones(k, dtype=np.int64)
    has_nan = _nan_slots(nan_cont)
    tile = _FALLBACK_TILE
    n_tiles = (m + tile - 1) // tile
    for t in prange(n_tiles):
        r0 = t * tile
        r1 = min(m, r0 + tile)
        for j in range(k):
            if is_cont[j]:
                sj = col_slot[j]
                n_edges = q_fallback_len[j]
                nb_reg = n_edges + 1
                for r in range(r0, r1):
                    row = eval_rows[r]
                    v = raw_cont[row, sj]
                    lo = 0
                    hi = n_edges
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if q_fallback[j, mid] <= v:
                            lo = mid + 1
                        else:
                            hi = mid
                    if has_nan[sj] and nan_cont[row, sj]:
                        lo = nb_reg
                    codes[j, r] = lo
            else:
                fs = col_slot[j]
                for r in range(r0, r1):
                    codes[j, r] = fixed_codes[eval_rows[r], fs]
    for j in prange(k):
        if is_cont[j]:
            nb_reg = q_fallback_len[j] + 1
            nx[j] = nb_reg + 1 if has_nan[col_slot[j]] else nb_reg
        else:
            nx[j] = fixed_nbins[j]
        kx[j] = _n_unique_codes(codes[j])
    return codes, nx, kx


@njit(cache=True, parallel=True, nogil=True)
def _fallback_codes(raw_cont, is_cont, fixed_codes, fixed_nbins, col_slot, q_fallback, q_fallback_len, eval_rows, nan_cont):
    """``(codes, bins, occupied bins)``: the codes of every column at the evaluation rows when no cut is accepted (``(columns, m)`` int16).

    A row that was NaN before the median fill keeps the column's NaN code ``nb_reg`` (one past the regular bins), and a column with any NaN has ``nb_reg + 1`` bins, as in the host kernel.
    """
    k = is_cont.shape[0]
    m = eval_rows.shape[0]
    codes = np.zeros((k, m), dtype=np.int16)
    nx = np.ones(k, dtype=np.int64)
    kx = np.ones(k, dtype=np.int64)
    for j in prange(k):
        xs = np.empty(m, dtype=np.int64)
        if is_cont[j]:
            sj = col_slot[j]
            col = np.empty(raw_cont.shape[0], dtype=raw_cont.dtype)
            for i in range(raw_cont.shape[0]):
                col[i] = raw_cont[i, sj]
            edges = q_fallback[j, : q_fallback_len[j]]
            _codes_at_rows(col, eval_rows, edges, xs)
            nb_reg = edges.shape[0] + 1
            has_nan = False
            for i in range(raw_cont.shape[0]):
                if nan_cont[i, sj]:
                    has_nan = True
                    break
            if has_nan:
                for r in range(m):
                    if nan_cont[eval_rows[r], sj]:
                        xs[r] = nb_reg
            nx[j] = nb_reg + 1 if has_nan else nb_reg
        else:
            fs = col_slot[j]
            for r in range(m):
                xs[r] = fixed_codes[eval_rows[r], fs]
            nx[j] = fixed_nbins[j]
        for r in range(m):
            codes[j, r] = xs[r]
        kx[j] = _n_unique_codes(xs)
    return codes, nx, kx


def eligible(n: int, n_classes_total: int, analytic_min_n: int, analytic_min_cell: float) -> bool:
    """The root split is decided analytically (enough rows, enough rows per cell) and the target has few enough classes for the kernel."""
    return bool(n >= int(analytic_min_n) and (float(n) / max(1.0, 2.0 * n_classes_total)) >= float(analytic_min_cell) and 2 <= n_classes_total <= MAX_CLASSES)


def _entropy(counts: np.ndarray, n: int) -> float:
    """Shannon entropy in nats of the class counts, in the host kernel's arithmetic order."""
    h = 0.0
    n_f = float(n)
    for c in counts:
        if c > 0:
            p = c / n_f
            h -= p * math.log(p)
    return h


def _prep_declined(prep_box: dict) -> bool:
    """True (and a throttled warning) when the host prep stopped before the bitsets: too many bins or too many classes for the device kernels, so the host path runs."""
    nx_max = int(prep_box["nx"].max())
    if nx_max <= MAX_BINS and "cls" in prep_box:
        return False
    log_throttle(logger, "_honest_null_device.prep_declined", logging.WARNING, "device honest null not used: %d bins (limit %d) or %d classes (limit %d); using the host path",
                 nx_max, MAX_BINS, int(prep_box.get("ny", 0)), MAX_CLASSES)
    return True


@njit(cache=True, parallel=True, nogil=True)
def _labels_at_rows(y_perm: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``y_perm[:, rows]`` as a C-contiguous matrix of the same integer type, one parallel task per permutation (the fancy-indexed gather of 999 x 30000 labels took 0.34 s on one core)."""
    out = np.empty((y_perm.shape[0], rows.shape[0]), dtype=y_perm.dtype)
    for b in prange(y_perm.shape[0]):
        for i in range(rows.shape[0]):
            out[b, i] = y_perm[b, rows[i]]
    return out


@njit(cache=True, parallel=True, nogil=True)
def _class_counts_rows(ys: np.ndarray, ny: int) -> np.ndarray:
    """``np.bincount(ys[b], minlength=ny)`` of every row ``b`` as an ``(permutations, ny)`` int64 matrix."""
    out = np.zeros((ys.shape[0], ny), dtype=np.int64)
    for b in prange(ys.shape[0]):
        for i in range(ys.shape[1]):
            out[b, ys[b, i]] += 1
    return out


@oom_resilient
def honest_null_columns_device(
    raw_cont: np.ndarray,
    is_cont: np.ndarray,
    fixed_codes: np.ndarray,
    fixed_nbins: np.ndarray,
    y_raw_perm: np.ndarray,
    y_codes_perm: np.ndarray,
    n_classes_total: int,
    min_split_size: int,
    max_depth: int,
    alpha: float,
    n_permutations: int,
    seed: int,
    analytic_min_n: int,
    analytic_min_cell: float,
    q_fallback: np.ndarray,
    q_fallback_len: np.ndarray,
    q_refine: np.ndarray,
    q_refine_len: np.ndarray,
    eval_rows: np.ndarray,
    col_slot: np.ndarray,
    nan_cont: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(plain, corrected)`` as ``honest_null_columns_bycol`` returns them, or ``None`` when the device path does not apply (see the module docstring)."""
    try:
        import cupy as cp

        from ._family_maxt_cuda_bits import DeviceBitsets, mi_matrix_bits_device
        from ._family_maxt_null_v2_njit import bitset_groups, label_bitsets_batch, xlogx_table
    except Exception as e:
        reraise_oom(e)
        logger.warning("Device honest-null imports failed (%s: %s); using the CPU null path", type(e).__name__, e)
        return None
    n_perm, n = y_raw_perm.shape
    k = is_cont.shape[0]
    m = eval_rows.shape[0]
    kc = raw_cont.shape[1] if bool(is_cont.any()) else 0
    if not eligible(n, n_classes_total, analytic_min_n, analytic_min_cell):
        return None
    prep_box: dict = {}

    def host_prep() -> None:
        """The host side of the MI pass (fallback codes, label bitsets, column bitset groups, class counts), run while the device scans for the acceptance when there are continuous columns."""
        # prange kernels, run beside the device scan and, with two column blocks in flight, beside the other block's host side
        with parallel_kernel_entry():
            _t = perf_counter()
            codes, nx, kx = _fallback_codes_tiled(raw_cont, is_cont, fixed_codes, fixed_nbins, col_slot, q_fallback, q_fallback_len, eval_rows, nan_cont)
            prep_box["codes"], prep_box["nx"], prep_box["kx"] = codes, nx, kx
            if int(nx.max()) > MAX_BINS:
                return
            # the permuted codes keep their own narrow integer type (int8 for a binary target): widening them to int64 made an 8x copy of the (permutations, rows) matrix
            ys = y_codes_perm if (eval_rows.shape[0] == y_codes_perm.shape[1] and bool(np.array_equal(eval_rows, np.arange(eval_rows.shape[0])))) else _labels_at_rows(np.ascontiguousarray(y_codes_perm), np.ascontiguousarray(eval_rows, dtype=np.int64))
            ny = int(ys.max()) + 1
            prep_box["ys"], prep_box["ny"] = ys, ny
            if ny > MAX_CLASSES:
                return
            words = (m + 63) // 64
            prep_box["cls"] = label_bitsets_batch(ys, ny, words)
            prep_box["prep"] = bitset_groups(np.ascontiguousarray(codes), nx)
            if ys is y_codes_perm:
                # every row of the full permuted-label matrix is a permutation of the same labels: one class-count vector serves all (256 serial bincounts of 2000000 labels were 2.4 s of a 14 s call)
                prep_box["counts_b"] = np.broadcast_to(np.bincount(ys[0], minlength=ny), (n_perm, ny))
            else:
                prep_box["counts_b"] = _class_counts_rows(ys, ny)  # one parallel pass; a bincount per permutation was 0.23 s for 999 permutations of 30000 rows
            record_fe_family_wall("stage:honest_host_prep", perf_counter() - _t)

    order = np.zeros((0, n), dtype=np.int32)
    tie = np.zeros((0, n), dtype=np.uint8)
    accepted_c = np.zeros((n_perm, 0), dtype=np.bool_)
    try:
        from functools import partial

        from mlframe.feature_selection.filters._honest_null_accept import _continuous_accept_block
        from mlframe.feature_selection.filters._oom_retry import retry_after_oom
        _t0 = perf_counter()
        accepted_c, order, tie = _continuous_accept_block(kc, raw_cont, y_raw_perm, n_classes_total, n, xlogx_table, cp, n_perm, min_split_size, alpha, accepted_c, order, tie, overlap_host_work=host_prep, analytic_min_n=analytic_min_n, analytic_min_cell=analytic_min_cell)
        record_fe_family_wall("stage:honest_accept_block", perf_counter() - _t0)
        if "codes" not in prep_box:
            host_prep()
        if _prep_declined(prep_box):
            return None
        nx, kx, counts_b = prep_box["nx"], prep_box["kx"], prep_box["counts_b"]
        cls, prep = prep_box["cls"], prep_box["prep"]
        _t0 = perf_counter()
        tab_m = xlogx_table(m)
        const_b = tab_m[m] - tab_m[counts_b].sum(axis=1)
        record_fe_family_wall("stage:honest_host_prep", perf_counter() - _t0)
        _t0 = perf_counter()
        mi = retry_after_oom(cp, partial(mi_matrix_bits_device, DeviceBitsets(cp, prep, nx, m), cls, const_b))
        record_fe_family_wall("stage:honest_mi_device", perf_counter() - _t0)
    except Exception as exc:
        reraise_oom(exc)
        logger.warning("device honest-null failed (%s: %s); falling back to the host path", type(exc).__name__, exc)
        return None
    ky = (counts_b > 0).sum(axis=1).astype(np.float64)  # Intentional float64: effective class counts of the Miller-Madow correction
    plain = np.ascontiguousarray(mi, dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    corrected = plain - (kx.astype(np.float64)[None, :] - 1.0) * (ky[:, None] - 1.0) / (2.0 * m)  # Intentional float64: Miller-Madow corrected MI
    if kc:
        accepted = np.zeros((n_perm, k), dtype=np.bool_)
        cont_cols = np.flatnonzero(is_cont)
        accepted[:, cont_cols] = accepted_c[:, col_slot[cont_cols]]
        items_b, items_j = np.nonzero(accepted)
        if items_b.size:
            from ._honest_null_accept import host_order_rows
            from ._mdlp_weighted_groups import log_table

            group_j, group_ptr, group_b = _pair_groups(items_b, items_j)
            order = host_order_rows(cp, order, col_slot[group_j])  # the redo reads only the accepted columns' rows of a device order
            with parallel_kernel_entry():  # a prange kernel, reached from the column-block pool
                _redo_accepted_by_column(
                    raw_cont,
                    order,
                    y_raw_perm,
                    y_codes_perm,
                    group_j,
                    group_ptr,
                    group_b,
                    col_slot,
                    n_classes_total,
                    min_split_size,
                    max_depth,
                    alpha,
                    n_permutations,
                    seed,
                    analytic_min_n,
                    analytic_min_cell,
                    q_fallback,
                    q_fallback_len,
                    q_refine,
                    q_refine_len,
                    eval_rows,
                    plain,
                    corrected,
                    nan_cont,
                    log_table(n),
                )
    return plain, corrected
