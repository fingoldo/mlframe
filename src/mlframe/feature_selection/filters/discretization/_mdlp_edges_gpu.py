"""Device screen of the MDLP edge search: the columns whose root split is rejected get their edges from one device sort, the others go to the host search.

The default MDLP search (significance-gated, ``mdlp_bin_edges``) of a column with no signal stops at its root: ``mdlp_weighted_root_rejects_tab`` scans the sorted column once, finds no significant cut, and the
column takes the collapsed fallback, the quantile edges of ``collapsed_fallback_nbins`` bins. On a wide frame most columns are such columns, and the host spent its edge stage sorting each one with its labels
and scanning it (33 s of a 100000 x 10000 fit on eight threads, the GPU 9 percent busy). Here a block of columns goes up as float32 (or comes from the frame store), ONE sort of 64-bit keys
``column | order-preserving value bits | label`` orders every column with its labels, and one thread block per column runs the root scan over the sorted keys:

* a cell is a run of equal values; inside it the labels are in ascending order (the label is the lowest field of the key), so the largest label of the cell that ends at row ``i`` is ``label[i]`` and the smallest
  of the next cell is ``label[i + 1]``: the host's candidate rule (``hi_prev != lo_cur`` with the size floor) is ``label[i] != label[i + 1]`` at a value boundary;
* the class counts left of the boundary are prefix counts (warp ballots), and the candidates are ranked by the split's weighted entropy in fixed point (``fixed_xlogx_table``, the device twin of the honest null);
* the kernel returns the candidate count, the distinct-value count, the non-finite count, the best cut with its left class counts, and the order statistics the fallback quantiles read.

The host recomputes the gain at that cut with the host scan's own arithmetic and commits a REJECTION only when it holds with a margin on the gain (the host's best gain is the maximum over the cuts within its rank
margin, so it can exceed the device cut's gain by rounding only, and the analytic p-value falls with the gain). A committed column gets the fallback edges from the order statistics with numpy's ``_lerp``
arithmetic, as ``_quantile_edges_of_sorted`` makes them from the full sort. Every other column (a significant or permutation-null root, a non-finite value, at most ``low_card_cap`` distinct values, a fallback
with fewer than two edges, which the sparse-dominance rule would rewrite) is computed by ``per_feature_edges`` as before, so the list is the host's for every column. Host or device is chosen by the
kernel-tuning entry ``mdlp_edges_backend`` (work = rows x columns).
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

import numpy as np
from numba import njit, prange

from .._device_budget import fit_items
from .._device_sort_safe import releases_cached_blocks
from .._fast_host_ops import put_columns, take_columns
from .._fe_frame_device_store import device_block_rows
from .._ktc_fallback import host_device_sweep, ktc_device_chooser, rows_fallback
from .._numba_utils_gamma import _analytic_p_value
from .._oom_retry import oom_resilient, reraise_oom
from ._partition_codes_gpu import edge_codes_rows_device
from ._partition_edges_gpu import _lerp_edges

logger = logging.getLogger(__name__)

__all__ = ["mdlp_edges_device", "mdlp_edges_device_chosen", "mdlp_root_screen_device"]

#: device bytes per cell of a block: the float32 rows (and the upload they are transposed from), the 64-bit keys, their sorted copy and the sort's scratch.
_BYTES_PER_CELL = 64
#: cells (rows x columns) from which the device takes the frame before a sweep has run.
DEVICE_FALLBACK_ROWS = 2_000_000
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [200_000, 1_000_000, 4_000_000, 16_000_000, 64_000_000]
_SWEEP_COLS = 100
_SALT = 1
#: largest label count the screen kernel carries in registers (a target above it is searched on the host).
MAX_CLASSES = 16
#: threads of the screen kernel's block (one block per column); the kernel's shared arrays are sized for it.
#: Measured on the GTX 1050 Ti at 82 columns x 100000 rows, two classes: 1.72 ms (IPC 2.41, issue slots 53 percent, achieved occupancy 0.58 from 82 blocks in two waves on 6 SMs; stalls: memory 42,
#: sync 18, execution dependency 15 percent; 31 load transactions a request, from the scattered fixed-point table reads of the left class counts). The block's sort takes 14.5 ms and its upload 8.6 ms.
# bench-attempt-rejected: 128 / 512 / 1024 threads a block took 2.28 / 2.83 / 5.28 ms against 1.72 for 256 (more chunk barriers, or fewer blocks than the SMs hold)
_THREADS = 256
#: the keyword arguments the screen reproduces; any other one (a fast-mode search, a Bonferroni depth correction, the optimal-joint plan cache) sends the call to the host
_KNOWN_KWARGS = frozenset(
    {
        "min_split_size", "max_depth", "max_adaptive_nbins", "mdlp_backend", "mdlp_scaled_min_split", "mdlp_max_y_classes", "mdlp_fast_mode", "mdlp_alpha", "mdlp_n_permutations",
        "mdlp_bonferroni", "mdlp_validated_seed", "mdlp_y_pseudo_classes", "low_card_cap", "collapsed_fallback_nbins", "sparse_separate_fallback_nbins",
    }
)

_SOURCE = r"""
#define WARPS (THREADS / 32)
// dtype-ok: rows is the float32 frame block (the screen takes float32 frames only)
extern "C" __global__ void mdlp_screen_keys(const float* __restrict__ rows, const unsigned char* __restrict__ lab, unsigned long long* __restrict__ key, const long long n, const long long cells) {
    // rows is (columns, n), one contiguous row per column; the key of a cell is column | order-preserving value bits | label
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cells) return;
    const long long c = idx / n;
    const unsigned int b = __float_as_uint(rows[idx] + 0.0f);  // -0.0 becomes +0.0: the host compares the values, and -0.0 == +0.0
    const unsigned int ordered = b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
    key[idx] = ((unsigned long long)c << 40) | ((unsigned long long)ordered << 8) | (unsigned long long)lab[idx - c * n];
}

__device__ __forceinline__ unsigned int value_bits(const unsigned long long k) { return (unsigned int)((k >> 8) & 0xFFFFFFFFull); }
__device__ __forceinline__ unsigned int float_bits(const unsigned int ordered) { return (ordered & 0x80000000u) ? (ordered & 0x7FFFFFFFu) : ~ordered; }

// dtype-ok: out_q holds float32 order statistics of a float32 frame, widened exactly on the host
extern "C" __global__ void mdlp_root_screen(const unsigned long long* __restrict__ sk, const long long n, const long long* __restrict__ tab, const int* __restrict__ total, const int min_split,
                                            const long long* __restrict__ qpos, const int n_q, int* __restrict__ out_int, int* __restrict__ out_left, float* __restrict__ out_q) {
    // one block per column; out_int[4 c ..]: candidates, value boundaries, non-finite values, the row ending the best cut's left side (-1: no candidate)
    __shared__ int warp_tot[NC][WARPS];
    __shared__ long long red_w[THREADS];
    __shared__ int red_i[THREADS];
    __shared__ int red_cnt[3][WARPS];
    __shared__ int winner;
    const int c = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const unsigned long long* s = sk + (long long)c * n;
    const unsigned int lanemask_le = 0xFFFFFFFFu >> (31 - lane);
    int carry[NC], left[NC], best_left[NC], tot[NC];
    #pragma unroll
    for (int q = 0; q < NC; ++q) { carry[q] = 0; best_left[q] = 0; tot[q] = total[q]; }
    long long best_w = 0x7fffffffffffffffLL;
    int best_i = -1, ncand = 0, nbound = 0, nonfinite = 0;
    for (long long base = 0; base < n; base += THREADS) {
        const long long i = base + tid;
        const bool valid = i < n;
        const bool has_next = i + 1 < n;
        const unsigned long long k = valid ? s[i] : 0ull;
        const unsigned long long kn = has_next ? s[i + 1] : 0ull;
        const int lab = (int)(k & 0xFFull);
        const unsigned int vb = value_bits(k);
        if (valid) nonfinite += (float_bits(vb) & 0x7F800000u) == 0x7F800000u;
        // inclusive prefix counts of every class up to row i: a ballot per class within the warp, the warps' totals through shared memory, the earlier chunks in ``carry``
        #pragma unroll
        for (int q = 0; q < NC; ++q) {
            const unsigned int m = __ballot_sync(0xFFFFFFFFu, valid && lab == q);
            left[q] = __popc(m & lanemask_le);
            if (lane == 0) warp_tot[q][warp] = __popc(m);
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < NC; ++q) {
            int before = carry[q], all = 0;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                const int t = warp_tot[q][w];
                before += (w < warp) ? t : 0;
                all += t;
            }
            left[q] += before;
            carry[q] += all;
        }
        __syncthreads();
        if (has_next && vb != value_bits(kn)) {
            ++nbound;
            const int nl = (int)(i + 1), nr = (int)(n - nl);
            if (nl >= min_split && nr >= min_split && lab != (int)(kn & 0xFFull)) {
                ++ncand;
                // the split's weighted entropy times n in fixed point (integer adds; the double adds of a Pascal card run at 1/32 of its rate)
                long long w = __ldg(tab + nl) + __ldg(tab + nr);
                #pragma unroll
                for (int q = 0; q < NC; ++q) w -= __ldg(tab + left[q]) + __ldg(tab + tot[q] - left[q]);
                if (w < best_w) {
                    best_w = w;
                    best_i = (int)i;
                    #pragma unroll
                    for (int q = 0; q < NC; ++q) best_left[q] = left[q];
                }
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ncand += __shfl_down_sync(0xFFFFFFFFu, ncand, off);
        nbound += __shfl_down_sync(0xFFFFFFFFu, nbound, off);
        nonfinite += __shfl_down_sync(0xFFFFFFFFu, nonfinite, off);
    }
    if (lane == 0) { red_cnt[0][warp] = ncand; red_cnt[1][warp] = nbound; red_cnt[2][warp] = nonfinite; }
    red_w[tid] = best_w;
    red_i[tid] = best_i;
    __syncthreads();
    if (tid == 0) {
        int a = 0, b = 0, f = 0;
        for (int w = 0; w < WARPS; ++w) { a += red_cnt[0][w]; b += red_cnt[1][w]; f += red_cnt[2][w]; }
        long long bw = 0x7fffffffffffffffLL;
        int bt = -1, bi = 0x7fffffff;
        for (int t = 0; t < THREADS; ++t) {  // the lowest weighted entropy, the first such cut on a tie
            if (red_i[t] >= 0 && (red_w[t] < bw || (red_w[t] == bw && red_i[t] < bi))) { bw = red_w[t]; bi = red_i[t]; bt = t; }
        }
        out_int[4 * c + 0] = a;
        out_int[4 * c + 1] = b;
        out_int[4 * c + 2] = f;
        out_int[4 * c + 3] = bt < 0 ? -1 : bi;
        winner = bt;
    }
    __syncthreads();
    if (tid == winner) {
        #pragma unroll
        for (int q = 0; q < NC; ++q) out_left[(long long)c * NC + q] = best_left[q];
    }
    if (tid < n_q) out_q[(long long)c * n_q + tid] = __uint_as_float(float_bits(value_bits(s[qpos[tid]])));
}
"""

_KERNELS: dict = {}
_KERNELS_LOCK = threading.Lock()


def _kernels(cp: Any, n_classes: int) -> tuple:
    """``(keys kernel, screen kernel)`` for ``n_classes`` labels, built once per process and class count (the module object is kept in the entry, so a new object at a freed address never gets the old one)."""
    key = (id(cp), int(n_classes))
    with _KERNELS_LOCK:
        entry = _KERNELS.get(key)
        if entry is None or entry[0] is not cp:
            module = cp.RawModule(code=_SOURCE, options=(f"-DNC={int(n_classes)}", f"-DTHREADS={_THREADS}"))
            entry = (cp, module.get_function("mdlp_screen_keys"), module.get_function("mdlp_root_screen"))
            _KERNELS[key] = entry
        return entry[1], entry[2]


def _order_stat_positions(n: int, n_bins: int) -> "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]":
    """``(positions, lower index, upper index, t)``: the sorted positions the ``n_bins + 1`` linear quantiles read, and for each quantile the index of its two order statistics in ``positions`` and its
    interpolation fraction, as ``_quantiles_of_sorted_njit`` computes them (``q * (n - 1)``, its floor, a quantile at the last position reading the maximum)."""
    q = np.linspace(0.0, 100.0, n_bins + 1) / 100.0
    v = q * (n - 1)
    lo = np.floor(v).astype(np.int64)
    t = v - lo
    lo = np.minimum(lo, n - 1)
    hi = np.minimum(lo + 1, n - 1)
    positions = np.unique(np.concatenate([lo, hi]))
    return positions, np.searchsorted(positions, lo), np.searchsorted(positions, hi), t


@njit(nogil=True, cache=True, parallel=True)
def _rejected_roots(stats: np.ndarray, left: np.ndarray, total: np.ndarray, n: int, log_tab: np.ndarray, h_full: float, n_cls: int, alpha: float, low_card_cap: int) -> np.ndarray:
    """Per column, whether the host's root scan rejects the root for certain: no non-finite value, more than ``low_card_cap`` distinct values, and no candidate cut, or the gain at the device's best cut
    (with the host scan's arithmetic) still not significant after a margin that covers the rounding by which the host's maximum gain can exceed it."""
    k = stats.shape[0]
    out = np.zeros(k, dtype=np.bool_)
    n_total = float(n)
    for j in prange(k):
        if stats[j, 2] != 0 or stats[j, 1] + 1 <= low_card_cap:
            continue
        n_cand = stats[j, 0]
        if n_cand == 0:
            out[j] = True
            continue
        nl_i = stats[j, 3] + 1
        nr_i = n - nl_i
        s_left = 0.0
        s_right = 0.0
        for q in range(total.shape[0]):
            if total[q] == 0:
                continue
            c = left[j, q]
            if c > 0:
                s_left += float(c) * log_tab[c]
            r = total[q] - c
            if r > 0:
                s_right += float(r) * log_tab[r]
        n_left = float(nl_i)
        n_right = float(nr_i)
        h_split = (n_left * (log_tab[nl_i] - s_left / n_left) + n_right * (log_tab[nr_i] - s_right / n_right)) / n_total
        gain = h_full - h_split
        gain_hi = gain + 1e-10 + 1e-9 * abs(gain)
        if gain_hi <= 0.0:
            out[j] = True
            continue
        out[j] = not (min(1.0, _analytic_p_value(gain_hi, n, n_cls) * max(1, n_cand)) < alpha)
    return out


def _screen_params(n: int, y: np.ndarray, kwargs: dict) -> "Optional[tuple[np.ndarray, int, float, int, float, int, int]]":
    """``(labels as uint8, class count, alpha, min split size, h_full, present classes, fallback bins)`` when the screen reproduces the host search for this call, else ``None``: the default validated search
    (no fast mode, no Bonferroni correction), a target the fused njit search takes (small non-negative integer labels) with at least two classes, the analytic null in force at this row count, and the
    root not stopped before its scan (``n >= 2 * min_split``, a positive depth)."""
    if any(key not in _KNOWN_KWARGS for key in kwargs) or kwargs.get("mdlp_fast_mode", False) or kwargs.get("mdlp_bonferroni", False):
        return None
    fallback_nbins = int(kwargs.get("collapsed_fallback_nbins", 5))
    if fallback_nbins < 3:  # fewer than two fallback edges: the sparse-dominance rule may rewrite them
        return None
    from .._adaptive_nbins_columns import _max_depth, _mdlp_labels
    from .._analytic_mi_null import _min_expected_cell, analytic_null_min_n
    from .._mdlp_weighted_groups import _use_jit_kernels, log_table

    if not _use_jit_kernels():
        return None
    labels = _mdlp_labels(y, kwargs)
    if labels.dtype.kind not in "iu" or labels.shape[0] != n or labels.size == 0:
        return None
    lo, hi = int(labels.min()), int(labels.max())
    if lo < 0 or hi + 1 > MAX_CLASSES:
        return None
    min_split = int(kwargs.get("min_split_size", 5))
    if kwargs.get("mdlp_scaled_min_split", False):
        min_split = max(min_split, int(0.02 * n))
    if _max_depth(kwargs) <= 0 or n < 2 * min_split:
        return None
    total = np.bincount(labels.astype(np.int64), minlength=hi + 1)
    n_cls = int((total > 0).sum())
    if n_cls <= 1 or n < analytic_null_min_n() or float(n) / max(1.0, 2.0 * n_cls) < _min_expected_cell():
        return None
    tab = log_table(n)
    s_full = 0.0
    for c in total:
        if c > 0:
            s_full += float(c) * tab[int(c)]
    h_full = tab[n] - s_full / float(n)
    if h_full <= 0.0:
        return None
    return labels.astype(np.uint8), hi + 1, float(kwargs.get("mdlp_alpha", 0.05)), min_split, float(h_full), n_cls, fallback_nbins


def _block_rows(cp: Any, arr: np.ndarray, j0: int, j1: int) -> Any:
    """The columns ``j0:j1`` of ``arr`` as a device ``(columns, rows)`` matrix: the frame store's columns when ``arr`` is a registered frame matrix, else the upload."""
    dev = device_block_rows(arr[:, j0:j1])
    if dev is not None:
        return dev
    view = arr[:, j0:j1]
    if view.flags.f_contiguous:
        return cp.asarray(view.T)  # columns already contiguous (the matrix of a column-major block): its transpose view goes up as the (columns, rows) matrix, with no host copy and no device transpose
    from .._gpu_resident_select_kernels import _transpose_to_cm

    return _transpose_to_cm(cp.asarray(take_columns(arr, slice(j0, j1))))


@releases_cached_blocks
@oom_resilient
def mdlp_root_screen_device(arr: np.ndarray, y: np.ndarray, kwargs: dict, fused: "Optional[dict]" = None) -> "Optional[tuple[np.ndarray, list]]":
    """``(rejected, edges)``: per column of the float32 matrix ``arr``, whether its MDLP root is certainly rejected, and for those columns the collapsed-fallback edges (``None`` elsewhere); ``None`` when the
    screen does not reproduce the host search for this call (see :func:`_screen_params`) or the device declines.

    ``fused`` (a dict with the host int8 matrix ``"codes"`` (n, k) and the boolean ``"done"`` (k,)) asks for the codes of the rejected columns whose fallback quantiles are distinct while the block is on the
    device; ``done[j]`` is set where ``codes[:, j]`` was written.
    """
    if arr.ndim != 2 or arr.dtype != np.float32 or int(arr.shape[0]) < 2:
        return None
    n, k = int(arr.shape[0]), int(arr.shape[1])
    params = _screen_params(n, y, kwargs)
    if params is None:
        return None
    labels, n_classes, alpha, min_split, h_full, n_cls, fallback_nbins = params
    low_card_cap = int(kwargs.get("low_card_cap", 32))
    try:
        import cupy as cp

        from .._device_sort_safe import device_room, device_sort
        from .._twin_launch import threads_for
        from .._honest_null_weighted_gpu import fixed_xlogx_table
        from .._mdlp_weighted_groups import log_table

        keys_kernel, screen_kernel = _kernels(cp, n_classes)
        col_block = min(fit_items(device_room(cp), n * _BYTES_PER_CELL, k, slack=3.4), 1 << 23)
        positions, lo_ix, hi_ix, t = _order_stat_positions(n, fallback_nbins)
        lab_d = cp.asarray(labels)
        tab_d = cp.asarray(fixed_xlogx_table(n))
        total_d = cp.asarray(np.bincount(labels, minlength=n_classes).astype(np.int32))
        pos_d = cp.asarray(positions.astype(np.int64))
        total = np.bincount(labels, minlength=n_classes).astype(np.int64)
        log_tab = log_table(n)
        rejected = np.zeros(k, dtype=bool)
        edges: list = [None] * k
        for j0 in range(0, k, col_block):
            j1 = min(k, j0 + col_block)
            b = j1 - j0
            rows = _block_rows(cp, arr, j0, j1)  # (b, n) float32
            cells = b * n
            keys = cp.empty(cells, dtype=cp.uint64)
            threads = threads_for(keys_kernel, cells)
            keys_kernel(((cells + threads - 1) // threads,), (threads,), (rows, lab_d, keys, np.int64(n), np.int64(cells)))
            keys = device_sort(keys, in_place=True)  # a short pool raises OutOfMemoryError here, where thrust would abort the process
            stats_d = cp.empty((b, 4), dtype=cp.int32)
            left_d = cp.zeros((b, n_classes), dtype=cp.int32)
            q_d = cp.empty((b, positions.shape[0]), dtype=cp.float32)
            screen_kernel(  # launch-ok: the kernel's shared arrays are sized for THREADS (a compile-time define) and one block scans one column
                (b,), (_THREADS,), (keys, np.int64(n), tab_d, total_d, np.int32(min_split), pos_d, np.int32(positions.shape[0]), stats_d, left_d, q_d)
            )
            del keys
            stats, left, order_stats = stats_d.get(), left_d.get(), q_d.get().astype(np.float64)  # Intentional float64: numpy's interpolation is double
            block_rejected = _rejected_roots(stats, left, total, n, log_tab, h_full, n_cls, alpha, low_card_cap)
            with np.errstate(invalid="ignore"):  # a column with an infinity interpolates inf - inf; the host searches it (its non-finite count is set)
                full = _lerp_edges(order_stats[:, lo_ix], order_stats[:, hi_ix], t[None, :])
            distinct = (np.diff(full, axis=1) > 0.0).all(axis=1)
            for i in np.flatnonzero(block_rejected):
                inner = np.unique(full[i])[1:-1]
                if inner.size >= 2:  # one edge or none: the sparse-dominance rule of the host may rewrite it
                    rejected[j0 + i] = True
                    edges[j0 + i] = np.ascontiguousarray(inner, dtype=np.float64)  # Intentional float64: bin-edge output contract
            if fused is not None:
                plain = np.flatnonzero(rejected[j0:j1] & distinct)
                if plain.size:
                    rows_d = rows if plain.size == b else rows[cp.asarray(plain)]
                    codes_t = edge_codes_rows_device(cp, rows_d, np.ascontiguousarray(full[plain, 1:-1]), np.int8)  # (rows, columns), as the host matrix takes them
                    put_columns(fused["codes"], j0 + plain, codes_t.get())  # numpy's fancy column assignment was 0.33 s a block
                    fused["done"][j0 + plain] = True
                    del rows_d, codes_t
            del rows, stats_d, left_d, q_d
        return rejected, edges
    except Exception as exc:  # no device / out of memory: the host search answers
        reraise_oom(exc)
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "mdlp_edges_gpu_unavailable", logging.WARNING, "device MDLP root screen unavailable (%s: %s); the host search runs", type(exc).__name__, exc)
        return None


def mdlp_edges_device(arr: np.ndarray, y: np.ndarray, kwargs: dict, fused: "Optional[dict]" = None, base: str = "quantile") -> "Optional[list]":
    """The list of inner bin edges per column of the float32 matrix ``arr`` as ``per_feature_edges(arr, y, method="mdlp", base=base, **kwargs)`` gives it: the columns whose root the device screen rejects
    get their fallback edges from it, the others are searched by ``per_feature_edges``; ``None`` when the call is not of this kind or the device declines (the caller runs ``per_feature_edges``).

    ``fused`` (an empty dict) asks for the codes of the screened columns in the same pass (see :func:`mdlp_root_screen_device`); it is filled with ``"codes"`` and ``"done"``."""
    if base != "quantile" or arr.dtype != np.float32 or arr.ndim != 2 or y is None or not mdlp_edges_device_chosen(int(arr.shape[0]) * int(arr.shape[1])):
        return None
    fused_try: "Optional[dict]" = None
    if fused is not None:
        fused_try = {"codes": np.empty(arr.shape, dtype=np.int8), "done": np.zeros(int(arr.shape[1]), dtype=bool)}
    got = mdlp_root_screen_device(arr, np.asarray(y).ravel(), kwargs, fused_try)
    if got is None:
        return None
    if fused is not None and fused_try is not None:
        fused.update(fused_try)
    rejected, found = got
    edges: list = found
    rest = np.flatnonzero(~rejected)
    if rest.size:
        from .._adaptive_nbins import per_feature_edges

        searched = per_feature_edges(take_columns(arr, rest), y=y, method="mdlp", base=base, **kwargs)
        for j, e in zip(rest, searched):
            edges[int(j)] = e
    return edges


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _sweep_inputs(dims: dict) -> tuple:
    """``(frame matrix, labels)``: ``dims["n_samples"]`` cells as 100 standard-normal float32 columns, a binary target that depends on the first column."""
    n = max(30_000, int(dims["n_samples"]) // _SWEEP_COLS)
    rng = np.random.default_rng(0)
    arr = rng.standard_normal((n, _SWEEP_COLS)).astype(np.float32)
    y = ((rng.random(n) < 0.3) | (arr[:, 0] > 1.0)).astype(np.int64)
    return (arr, y)


def _as_matrix(edges: list) -> np.ndarray:
    """The edge lists as one ``(columns, 1 + longest)`` matrix: the edge count, then the edges, zero-padded (for the sweep's exact comparison)."""
    rows = [np.asarray(e, dtype=np.float64) for e in edges]  # Intentional float64: comparison matrix of double edges
    width = 1 + max((e.size for e in rows), default=0)
    out = np.zeros((len(rows), width), dtype=np.float64)  # Intentional float64: comparison matrix of double edges
    for j, e in enumerate(rows):
        out[j, 0] = e.size
        out[j, 1 : 1 + e.size] = e
    return out


def _sweep_host(arr: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The host search's edges of every column."""
    from .._adaptive_nbins import per_feature_edges
    from .._adaptive_nbins_columns import clear_edge_memo

    clear_edge_memo()  # the host search memoises each column's edges by content: a repeat of the same sweep input would time the memo
    return _as_matrix(per_feature_edges(arr, y=y, method="mdlp"))


def _sweep_device(arr: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The screened edges of the same frame (the host search for the columns the screen leaves); a failure raises, so it is never recorded as a host time."""
    from .._adaptive_nbins_columns import clear_edge_memo

    clear_edge_memo()
    got = mdlp_root_screen_device(arr, y, {})
    if got is None:
        raise RuntimeError("mdlp_edges_backend: the device screen declined the sweep input")
    rejected, edges = got
    rest = np.flatnonzero(~rejected)
    if rest.size:
        from .._adaptive_nbins import per_feature_edges

        for j, e in zip(rest, per_feature_edges(np.ascontiguousarray(arr[:, rest]), y=y, method="mdlp")):
            edges[int(j)] = e
    return _as_matrix(edges)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="mdlp_edges_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=0.0, atol=0.0, residency=False),  # the columns live in a host frame in both cases
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="mdlp_edges_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for mdlp_edges_backend failed: %s", e)
    _SPEC = None

mdlp_edges_device_chosen = ktc_device_chooser(__name__, "mdlp_edges_backend", env="MLFRAME_MDLP_EDGES_DEVICE", pairs=False)
