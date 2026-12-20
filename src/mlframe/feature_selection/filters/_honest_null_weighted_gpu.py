"""Device twin of ``weighted_root_accepts``: the weighted-cell root verdicts of the columns with tied values.

The honest null's device kernels score each sorted row boundary with the labels of the two rows next to it, which is the weighted-cell search only when every cell
(a run of equal values) is one row. The columns with a tied value were decided on the host by ``weighted_root_accepts``: one streamed pass over the n sorted rows
per (permutation, column), on the CPU. A float32 column of 100000 standard-normal draws repeats about 70 of its values, so on such a frame every column took that
path: at 100000 x 10000 the screen's FDR floor ran for more than 16 minutes on the host while the device idled.

Here one device thread scans one (permutation, column): the same cells, the same candidate rule (a boundary is a class boundary when the largest label of the cell
before it differs from the smallest label of the cell after it), the same size floor. Candidates are compared by the split's weighted entropy from a fixed-point table
of ``c ln c`` over integer counts; the gain is then recomputed once at the best cut with the host's arithmetic. The host turns (gain, candidates) into verdicts with
the host's own p-value code (``weighted_root_verdicts``). The verdicts equal the host's; a cut whose gain is within rounding of another's may be the other one,
which changes the gain in its last bits only.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any

import numpy as np
from numba import njit, prange

from ._numba_utils_gamma import _analytic_p_value
from ._numba_utils_mdlp_weighted import _class_totals

logger = logging.getLogger(__name__)

#: below this many (permutation, column, row) steps the host kernel is quicker than the device launch and the upload of the sort order
DEVICE_MIN_STEPS = 1 << 26

_SOURCE = r"""
#define TILE 4
// dtype-ok: out_gain is always a double buffer, the gain the host's double-precision p-value test reads
extern "C" __global__ void weighted_root_scan(const int* __restrict__ order, const unsigned char* __restrict__ tie, const signed char* __restrict__ y_t,
                                              const long long* __restrict__ tab, const int* __restrict__ total, const int n, const int n_perm, const int n_cols,
                                              const int min_split, const double h_full, double* __restrict__ out_gain, int* __restrict__ out_ncand) {
    // one thread per (column, permutation), permutations fastest: a warp is full whatever the permutation count, and its threads walk the cells of one or two columns
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n_cols * n_perm) return;
    const int t = (int)(idx / n_perm);
    const int b = (int)(idx - (long long)t * n_perm);
    const int* ord = order + (long long)t * n;
    const unsigned char* tj = tie + (long long)t * n;
    int left[NC], cell[NC], best_left[NC], tot[NC];
    #pragma unroll
    for (int k = 0; k < NC; ++k) { left[k] = 0; cell[k] = 0; best_left[k] = 0; tot[k] = total[k]; }
    int n_left = 0, best_nl = -1, ncand = 0, ncells = 0, hi_prev = -1;
    long long w_min = 0x7fffffffffffffffLL;
    for (int i0 = 0; i0 < n; i0 += TILE) {
        // the labels of TILE sorted rows are requested before any is used: their loads are in flight together instead of one row's after the other's
        int lab[TILE];
        unsigned char tt[TILE];
        #pragma unroll
        for (int u = 0; u < TILE; ++u) {
            const int i = i0 + u;
            lab[u] = i < n ? (int)y_t[(long long)__ldg(ord + i) * n_perm + b] : 0;
            tt[u] = i < n - 1 ? __ldg(tj + i) : 0;
        }
        #pragma unroll
        for (int u = 0; u < TILE; ++u) {
            if (i0 + u >= n) break;
            #pragma unroll
            for (int k = 0; k < NC; ++k) cell[k] += (lab[u] == k);  // no indexing by a label: the counts stay in registers
            if (tt[u]) continue;  // the cell goes on: the next sorted row has the same value
            int lo = -1, hi = -1;
            #pragma unroll
            for (int k = 0; k < NC; ++k) {
                if (cell[k] > 0) { if (lo < 0) lo = k; hi = k; }
            }
            if (ncells > 0) {
                const int n_right = n - n_left;
                if (n_left >= min_split && n_right >= min_split && n_left > 0 && n_right > 0 && hi_prev != lo) {
                    ++ncand;
                    // the split's weighted entropy times n in fixed point (integer adds: the double adds of a Pascal card run at 1/32 of its rate)
                    long long w = __ldg(tab + n_left) + __ldg(tab + n_right);
                    #pragma unroll
                    for (int k = 0; k < NC; ++k) w -= __ldg(tab + left[k]) + __ldg(tab + tot[k] - left[k]);
                    if (w < w_min) {
                        w_min = w;
                        best_nl = n_left;
                        #pragma unroll
                        for (int k = 0; k < NC; ++k) best_left[k] = left[k];
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < NC; ++k) { left[k] += cell[k]; n_left += cell[k]; cell[k] = 0; }
            hi_prev = hi;
            ++ncells;
        }
    }
    double gain = -1e300;
    if (best_nl >= 0) {  // the host's arithmetic (_split_entropy) at the best cut
        const double n_total = (double)n, nl = (double)best_nl, nr = n_total - nl;
        double s_left = 0.0, s_right = 0.0;
        #pragma unroll
        for (int k = 0; k < NC; ++k) {
            const double l = (double)best_left[k], r = (double)tot[k] - l;
            s_left += l > 0.0 ? l * log(l) : 0.0;
            s_right += r > 0.0 ? r * log(r) : 0.0;
        }
        const double h = (nl * (log(nl) - s_left / nl) + nr * (log(nr) - s_right / nr)) / n_total;
        gain = h_full - h;
    }
    out_gain[idx] = gain;
    out_ncand[idx] = ncand;
}
"""

_KERNELS: dict = {}
_KERNELS_LOCK = threading.Lock()


def fixed_xlogx_table(n: int) -> np.ndarray:
    """``round(c ln c * 2**s)`` for ``c = 0..n`` as int64, the scale ``2**s`` (at most ``2**32``) leaving room for the sum of six terms: the candidates of the scan are compared in these units.
    At 2**32 a term is within 2**-33 of ``c ln c``, the precision of a double near 10**6, so the comparison is as fine as the double one; the gain is computed in double at the chosen cut."""
    from ._family_maxt_null_v2_njit import xlogx_table

    t = xlogx_table(int(n))
    top = float(t[-1]) if t.shape[0] else 0.0
    s = int(min(32, max(0, math.floor(62 - math.log2(8.0 * top + 1.0)))))
    out: np.ndarray = np.rint(t * float(2**s)).astype(np.int64)
    return out


def _kernel(cp: Any, n_classes: int) -> Any:
    """The scan compiled for ``n_classes`` label values (per-thread count arrays of that size), once per process and class count; no fused multiply-add, so the gain rounds as the host's."""
    key = (id(cp), int(n_classes))
    with _KERNELS_LOCK:
        entry = _KERNELS.get(key)
        if entry is None or entry[0] is not cp:  # the module object is kept in the entry, so a new object at a freed address never gets the old kernel
            entry = (cp, cp.RawKernel(_SOURCE, "weighted_root_scan", options=("--fmad=false", f"-DNC={int(n_classes)}")))
            _KERNELS[key] = entry
        return entry[1]


@njit(cache=True, nogil=True, parallel=True)
def weighted_root_verdicts(gain: np.ndarray, n_cand: np.ndarray, n_total: float, n_cls: int, alpha: float, analytic_min_n: int, analytic_min_cell: float) -> np.ndarray:
    """``(permutations, columns)`` verdicts from the best gain and the candidate count of each, as the tail of ``_weighted_root_accepts_one`` decides them."""
    out = np.zeros(gain.shape, dtype=np.bool_)
    analytic = n_total >= analytic_min_n and (n_total / max(1.0, 2.0 * n_cls)) >= analytic_min_cell
    for b in prange(gain.shape[0]):
        for t in range(gain.shape[1]):
            g = gain[b, t]
            c = n_cand[b, t]
            if c == 0 or g <= 0.0:
                continue
            if not analytic:
                out[b, t] = True
                continue
            out[b, t] = min(1.0, _analytic_p_value(g, int(n_total), n_cls) * max(1, c)) < alpha
    return out


def weighted_root_scan_device(cp: Any, order: np.ndarray, tie: np.ndarray, y_perm: np.ndarray, slots: np.ndarray, total: np.ndarray, min_split_size: int, h_full: float) -> "tuple[np.ndarray, np.ndarray]":
    """``(gain, candidates)``, each ``(permutations, len(slots))``, of the weighted-cell root search of the columns ``slots`` of ``order`` / ``tie`` under every row of ``y_perm``. The sort order of
    the columns is uploaded in blocks that fit the memory pool; the permuted labels once, rows by permutations so a warp of permutations reads one segment of a row."""
    from ._fe_gpu_vram import pool_column_block

    n_perm, n = int(y_perm.shape[0]), int(order.shape[1])
    kernel = _kernel(cp, int(total.shape[0]))
    y_t = cp.asarray(np.ascontiguousarray(np.asarray(y_perm, dtype=np.int8).T))
    tab = cp.asarray(fixed_xlogx_table(n))
    tot = cp.asarray(np.asarray(total, dtype=np.int32))
    gain = np.empty((slots.shape[0], n_perm), dtype=np.float64)  # Intentional float64: the gains go into the host's p-value test
    ncand = np.empty((slots.shape[0], n_perm), dtype=np.int32)
    from ._twin_launch import threads_for

    block = pool_column_block(cp, n, bytes_per_column_row=5, min_block=1, fallback=64, what="weighted root scan", slack=2.0)
    for c0 in range(0, slots.shape[0], block):
        cols = slots[c0 : c0 + block]
        d_order = cp.asarray(np.ascontiguousarray(order[cols]))
        d_tie = cp.asarray(np.ascontiguousarray(tie[cols]))
        d_gain = cp.empty((cols.shape[0], n_perm), dtype=cp.float64)  # Intentional float64: see above
        d_ncand = cp.empty((cols.shape[0], n_perm), dtype=cp.int32)
        work = cols.shape[0] * n_perm
        threads = threads_for(kernel, work)
        kernel(
            ((work + threads - 1) // threads,),
            (threads,),
            (d_order, d_tie, y_t, tab, tot, np.int32(n), np.int32(n_perm), np.int32(cols.shape[0]), np.int32(min_split_size), np.float64(h_full), d_gain, d_ncand),  # Intentional float64: host statistic
        )
        gain[c0 : c0 + cols.shape[0]] = cp.asnumpy(d_gain)
        ncand[c0 : c0 + cols.shape[0]] = cp.asnumpy(d_ncand)
        del d_order, d_tie, d_gain, d_ncand
    return np.ascontiguousarray(gain.T), np.ascontiguousarray(ncand.T)


def weighted_root_accepts_device(
    order: np.ndarray, tie: np.ndarray, y_perm: np.ndarray, slots: np.ndarray, n_classes_total: int, min_split_size: int, alpha: float, analytic_min_n: int, analytic_min_cell: float
) -> "np.ndarray | None":
    """``weighted_root_accepts`` on the device: the same ``(permutations, len(slots))`` verdicts, or ``None`` when the device cannot run it (no cupy, labels outside int8, a device failure), for the
    caller to run the host kernel."""
    n_perm, n = int(y_perm.shape[0]), int(order.shape[1])
    if n_classes_total > 127 or n_perm == 0 or slots.shape[0] == 0:
        return None
    total = np.bincount(np.asarray(y_perm[0], dtype=np.int64), minlength=n_classes_total).astype(np.int64)  # every row of ``y_perm`` permutes the same labels
    n_cls, n_total, s_full = _class_totals(total)
    if n < 2 * min_split_size or n_cls <= 1:
        return np.zeros((n_perm, slots.shape[0]), dtype=np.bool_)
    h_full = math.log(n_total) - s_full / n_total  # the host kernel's arithmetic
    if h_full <= 0.0:
        return np.zeros((n_perm, slots.shape[0]), dtype=np.bool_)
    try:
        import cupy as cp

        gain, ncand = weighted_root_scan_device(cp, order, tie, y_perm, np.asarray(slots, dtype=np.int64), total, int(min_split_size), float(h_full))
    except Exception as exc:  # no usable device: the host kernel gives the same verdicts
        logger.info("weighted root scan on the device failed (%s: %s); the host decides the tied columns", type(exc).__name__, exc)
        return None
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    with parallel_kernel_entry():  # reached from the accept blocks' thread pool: one thread at a time inside a prange region
        verdicts: "np.ndarray | None" = weighted_root_verdicts(gain, ncand, float(n_total), int(n_cls), float(alpha), int(analytic_min_n), float(analytic_min_cell))
    return verdicts
