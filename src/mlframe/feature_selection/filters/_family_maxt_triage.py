"""Analytic triage of the family-wise max-T gate: the columns an analytic bound already passes or fails before the permutation null (carved out of _family_maxt_gate for its size; re-exported there)."""

from __future__ import annotations

import numpy as np
from mlframe._numba_parallel_guard import parallel_kernel_entry
from numba import njit
from numba import prange

# Analytic triage of a family before any permutation is drawn. The permutation test spends B x K x n histogram updates to learn what the G-test
# tail already says when a candidate is far from the null: a pair family of 1944 columns at 10000 rows needed 4-7 s per block of 256 permutations
# and 39 blocks to confirm candidates whose MI is 50-100 times the null maximum.
#   pass  : Bonferroni over every column of the family, sum_j P(MI_j >= M) with the chi-square tail of 2*n*M at that column's degrees of freedom.
#           The family maximum can exceed M only if some column does, so this bounds the exact maxT p-value from above; the pass margin below
#           absorbs a tail error of that factor.
#   fail  : the batch's own best column already exceeds its single-column tail by more than _ANALYTIC_FAIL_FACTOR x alpha. The family maximum is at
#           least that column's null MI, so the exact exceedance rate is at least as large and the permutation test would reject.
#   gray  : everything in between goes to the exact permutation test, as before.
# Both bounds rest on the chi-square null of the plug-in MI, which needs dense tables: the family is triaged only when the average expected
# count per cell is at least _ANALYTIC_DENSITY x the sparsity floor of the analytic null; sparse tables use the permutation test alone.
_ANALYTIC_PASS_MARGIN = 0.01


_ANALYTIC_FAIL_FACTOR = 3.0


_ANALYTIC_DENSITY = 4.0


@njit(cache=True, parallel=True, nogil=True)
def _occupied_bins(cols: np.ndarray, n_x: np.ndarray) -> np.ndarray:
    """Number of distinct codes present in every row of ``cols`` (k x n integer codes)."""
    k = cols.shape[0]
    n = cols.shape[1]
    out = np.zeros(k, dtype=np.int64)
    for j in prange(k):
        seen = np.zeros(n_x[j], dtype=np.bool_)
        c = 0
        for i in range(n):
            v = cols[j, i]
            if not seen[v]:
                seen[v] = True
                c += 1
        out[j] = c
    return out


def _analytic_triage(cols, n_x, y, n_y, observed, starts, alpha, inverse=None) -> "np.ndarray | None":
    """Per-batch status from the chi-square null: +1 certified pass, -1 certified fail, 0 undecided; None when the analytic null does not apply.

    ``starts`` are the batch boundaries into ``observed`` (batch b spans ``starts[b]:starts[b + 1]``). ``cols`` / ``n_x`` hold the DISTINCT columns of the family and ``inverse`` maps each column
    of ``observed`` to its row in them (``None``: no repeated columns). The Bonferroni sum keeps counting every column of the family: the chi-square tail is an approximation, and the pass margin
    was calibrated against that count (summing over the distinct columns only let the batches through that the exact test rejects).
    """
    from ._analytic_mi_null import analytic_null_enabled

    if not analytic_null_enabled():
        return None
    n_rows = int(cols.shape[1])
    if n_rows <= 0:
        return None
    with parallel_kernel_entry():
        nx_occ = _occupied_bins(cols, n_x)
    return _analytic_triage_core(n_rows, nx_occ, y, n_y, observed, starts, alpha, inverse)


def _analytic_triage_core(n_rows, nx_occ, y, n_y, observed, starts, alpha, inverse=None) -> "np.ndarray | None":
    """:func:`_analytic_triage` from the row count and the occupied-bin count of every distinct column, so a caller that holds the columns on the device needs no host copy of them."""
    from ._analytic_mi_null import _chi2_sf, _min_expected_cell

    ny_occ = int(np.count_nonzero(np.bincount(y, minlength=int(n_y))))
    if ny_occ < 2 or n_rows <= 0:
        return None
    if n_rows / float(max(int(nx_occ.max()), 1) * ny_occ) < _ANALYTIC_DENSITY * _min_expected_cell():
        return None
    df_distinct = (nx_occ - 1) * (ny_occ - 1)
    df = df_distinct if inverse is None else df_distinct[inverse]
    starts = np.asarray(starts)
    n_batches = len(starts) - 1
    widths = np.diff(starts)
    nonempty = widths > 0
    best = np.zeros(n_batches, dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    best_df = np.zeros(n_batches, dtype=np.int64)
    if bool(np.all(widths == 1)):
        best[:] = observed
        best_df[:] = df
    else:
        for b in np.flatnonzero(nonempty):
            seg = observed[starts[b] : starts[b + 1]]
            j = int(np.argmax(seg))
            best[b] = seg[j]
            best_df[b] = df[starts[b] + j]
    g = 2.0 * n_rows * best
    # Bonferroni upper bound: columns are grouped by their degrees of freedom (a handful of distinct values), constant columns never exceed M > 0.
    p_bonf = np.zeros(n_batches, dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    for d in np.unique(df[df > 0]):
        # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        tail = np.asarray(_chi2_sf(g, float(d)), dtype=np.float64)
        p_bonf += float(np.count_nonzero(df == d)) * tail
    p_single = np.ones(n_batches, dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    pos = nonempty & (best > 0.0) & (best_df > 0)
    for d in np.unique(best_df[pos]):
        sel = pos & (best_df == d)
        # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        p_single[sel] = np.asarray(_chi2_sf(g[sel], float(d)), dtype=np.float64)
    status = np.zeros(n_batches, dtype=np.int8)
    status[pos & (p_bonf <= alpha * _ANALYTIC_PASS_MARGIN)] = 1
    status[~pos | (p_single > alpha * _ANALYTIC_FAIL_FACTOR)] = -1
    return status
