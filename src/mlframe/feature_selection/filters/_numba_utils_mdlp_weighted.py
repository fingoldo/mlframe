"""Numba twin of the production weighted-cell MDLP cut search (``_mdlp_weighted_groups.mdlp_weighted_splits``) for the honest null kernels.

The default (significance-validated) binning keeps exact duplicate ``(x, y)`` pairs as weights: each distinct ``x`` is one cell with its per-class counts, the
best cut is searched between cells, a node is accepted by the analytic G-test (large, dense nodes) or by the atom-stratified permutation null, and the cut point is
``_edge_between`` of the two cells. The honest null re-runs that search on every permuted target, so it must make the same decisions: this kernel calls the same njit
building blocks (``_group_bounds``, ``_grouped_best_split_njit``, ``_unit_permutation_null_njit``, ``_edge_between``) with the same node seeds, and builds the same
null atoms as ``_null_atoms``. Only ``bonferroni=False`` (the production default) is modelled.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from ._mdlp_weighted_groups import _group_bounds, _grouped_best_split_njit, _grouped_best_split_tab_njit, _unit_permutation_null_njit, _unit_permutation_null_tab_njit, _unit_permutation_null_tab_par_njit, PAR_NULL_MIN_ATOMS, _xlogx_count
from ._numba_utils_gamma import _analytic_p_value
from ._numba_utils_split_edge import _edge_between


@njit(cache=True, nogil=True)
def _weighted_cells(xs: np.ndarray, ys: np.ndarray, n_classes_total: int) -> tuple[np.ndarray, np.ndarray]:
    """``(cell values, (n_cells, n_classes_total) counts)`` of a column sorted by x: one cell per distinct value (``class_count_matrix`` before class compaction)."""
    n = xs.shape[0]
    n_cells = 1 if n > 0 else 0
    for i in range(1, n):
        if xs[i] != xs[i - 1]:
            n_cells += 1
    cells = np.empty(n_cells, dtype=np.float64)  # Intentional float64: cell values at the production binning width (class_count_matrix widens to double)
    counts = np.zeros((n_cells, n_classes_total), dtype=np.int64)
    g = -1
    for i in range(n):
        if i == 0 or xs[i] != xs[i - 1]:
            g += 1
            cells[g] = xs[i]
        counts[g, ys[i]] += 1
    return cells, counts


@njit(cache=True, nogil=True)
def _cell_atoms(counts_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(cell, size, label)`` of the atoms in cell order: a single-class cell is one atom of its whole weight, a mixed cell one size-1 atom per row (classes ascending)."""
    n_cells, n_cls = counts_c.shape
    n_atoms = 0
    for g in range(n_cells):
        n_present = 0
        rows = 0
        for k in range(n_cls):
            if counts_c[g, k] > 0:
                n_present += 1
                rows += counts_c[g, k]
        n_atoms += 1 if n_present == 1 else rows
    cell = np.empty(n_atoms, dtype=np.int64)
    size = np.empty(n_atoms, dtype=np.int64)
    label = np.empty(n_atoms, dtype=np.int64)
    a = 0
    for g in range(n_cells):
        n_present = 0
        only = -1
        for k in range(n_cls):
            if counts_c[g, k] > 0:
                n_present += 1
                only = k
        if n_present == 1:
            cell[a] = g
            size[a] = counts_c[g, only]
            label[a] = only
            a += 1
            continue
        for k in range(n_cls):
            for _ in range(counts_c[g, k]):
                cell[a] = g
                size[a] = 1
                label[a] = k
                a += 1
    return cell, size, label


@njit(cache=True, nogil=True)
def _atoms_by_size(cell: np.ndarray, size: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The atoms stably sorted by size: the build order when every atom is one row, a counting sort for small sizes (the order of the stable mergesort without its log n passes; sizes are row
    counts of cells, mostly small), the mergesort otherwise."""
    n_atoms = size.shape[0]
    max_size = 0
    for a in range(n_atoms):
        max_size = max(max_size, size[a])
    if max_size <= 1:
        return cell, size, label
    if max_size > 4 * n_atoms + 64:
        order = np.argsort(size, kind="mergesort")
        return cell[order], size[order], label[order]
    start = np.zeros(max_size + 2, dtype=np.int64)
    for a in range(n_atoms):
        start[size[a] + 1] += 1
    for v in range(1, max_size + 2):
        start[v] += start[v - 1]
    atom_cell = np.empty(n_atoms, dtype=np.int64)
    atom_size = np.empty(n_atoms, dtype=np.int64)
    atom_label = np.empty(n_atoms, dtype=np.int64)
    for a in range(n_atoms):
        d = start[size[a]]
        start[size[a]] += 1
        atom_cell[d] = cell[a]
        atom_size[d] = size[a]
        atom_label[d] = label[a]
    return atom_cell, atom_size, atom_label


@njit(cache=True, nogil=True)
def _stratum_starts(atom_size: np.ndarray) -> np.ndarray:
    """The first index of every run of equal sizes in the size-sorted atoms, then the atom count."""
    n_atoms = atom_size.shape[0]
    n_strata = 1 if n_atoms > 0 else 0
    for i in range(1, n_atoms):
        if atom_size[i] != atom_size[i - 1]:
            n_strata += 1
    stratum_start = np.empty(n_strata + 1, dtype=np.int64)
    stratum_start[0] = 0
    s = 1
    for i in range(1, n_atoms):
        if atom_size[i] != atom_size[i - 1]:
            stratum_start[s] = i
            s += 1
    stratum_start[n_strata] = n_atoms
    return stratum_start


@njit(cache=True, nogil=True)
def _null_atoms_njit(counts_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``_mdlp_weighted_groups._null_atoms``: a single-class cell is one atom of its whole weight, a mixed cell one size-1 atom per row (classes ascending); atoms stably sorted by size, with the
    boundaries of the equal-size strata."""
    cell, size, label = _cell_atoms(counts_c)
    atom_cell, atom_size, atom_label = _atoms_by_size(cell, size, label)
    return atom_cell, atom_size, atom_label, _stratum_starts(atom_size)


@njit(cache=True, nogil=True)
def mdlp_weighted_cuts_presorted(
    xs: np.ndarray,
    ys: np.ndarray,
    n_classes_total: int,
    min_split_size: int,
    max_depth: int,
    alpha: float,
    n_permutations: int,
    seed: int,
    analytic_min_n: int,
    analytic_min_cell: float,
) -> np.ndarray:
    """Sorted inner cut points of a column presorted by x (``ys`` its labels ``0..n_classes_total-1`` in that order), the cuts ``mdlp_weighted_splits`` returns.

    The tree is walked depth-first with an explicit stack (numba does not cache recursive functions); each node's seed depends only on the root seed, its depth and its
    best cell, so the walk order does not change any decision."""
    cells, counts = _weighted_cells(xs, ys, n_classes_total)
    n_cells_root = cells.shape[0]
    out = np.empty(max(1, n_cells_root), dtype=np.float64)  # Intentional float64: MDLP cut points at the production binning width
    n_out = 0
    cap = 2 * max_depth + 8
    st_s = np.empty(cap, dtype=np.int64)
    st_e = np.empty(cap, dtype=np.int64)
    st_d = np.empty(cap, dtype=np.int64)
    st_s[0] = 0
    st_e[0] = n_cells_root
    st_d[0] = 0
    top = 1 if n_cells_root > 0 else 0
    present = np.zeros(n_classes_total, dtype=np.bool_)
    while top > 0:
        top -= 1
        s = st_s[top]
        e = st_e[top]
        depth = st_d[top]
        n_total = 0
        n_cls = 0
        for k in range(n_classes_total):
            tot = 0
            for g in range(s, e):
                tot += counts[g, k]
            present[k] = tot > 0
            if tot > 0:
                n_cls += 1
            n_total += tot
        if n_total < 2 * min_split_size or depth >= max_depth or e - s < 2:
            continue
        if n_cls <= 1:
            continue
        counts_c = np.empty((e - s, n_cls), dtype=np.int64)
        kk = 0
        for k in range(n_classes_total):
            if present[k]:
                for g in range(s, e):
                    counts_c[g - s, kk] = counts[g, k]
                kk += 1
        lo_arr, hi_arr = _group_bounds(counts_c)
        best_cell, gain, n_cand = _grouped_best_split_njit(counts_c, lo_arr, hi_arr, min_split_size)
        if best_cell < 0 or gain <= 0.0:
            continue
        if n_total >= analytic_min_n and (float(n_total) / max(1.0, 2.0 * n_cls)) >= analytic_min_cell:
            p_value = min(1.0, _analytic_p_value(gain, n_total, n_cls) * max(1, n_cand))
            accepted = p_value < alpha
        else:
            atom_cell, atom_size, atom_label, stratum_start = _null_atoms_njit(counts_c)
            null_gains = _unit_permutation_null_njit(
                atom_cell, atom_size, atom_label, stratum_start, e - s, n_cls, min_split_size, n_permutations, seed + depth * 7919 + best_cell
            )
            null_gains.sort()
            q_idx = max(0, min(math.ceil((1.0 - alpha) * n_permutations) - 1, n_permutations - 1))
            accepted = gain > null_gains[q_idx]
        if not accepted:
            continue
        out[n_out] = _edge_between(cells[s + best_cell], cells[s + best_cell + 1])
        n_out += 1
        st_s[top] = s
        st_e[top] = s + best_cell + 1
        st_d[top] = depth + 1
        top += 1
        st_s[top] = s + best_cell + 1
        st_e[top] = e
        st_d[top] = depth + 1
        top += 1
    cuts: np.ndarray = out[:n_out].copy()
    cuts.sort()
    return cuts


@njit(cache=True, nogil=True)
def mdlp_weighted_cuts_presorted_tab(
    xs: np.ndarray,
    ys: np.ndarray,
    n_classes_total: int,
    min_split_size: int,
    max_depth: int,
    alpha: float,
    n_permutations: int,
    seed: int,
    analytic_min_n: int,
    analytic_min_cell: float,
    log_tab: np.ndarray,
    par_null: bool = False,
) -> np.ndarray:
    """``mdlp_weighted_cuts_presorted`` with the split search reading ``log`` of the counts from ``log_tab`` (``_mdlp_weighted_groups.log_table`` of at least ``xs.shape[0]``): the same cuts, bit
    for bit. A node holding every class searches a view of the cell counts instead of a compacted copy (the root's copy was 1.6 MB at 100000 rows)."""
    cells, counts = _weighted_cells(xs, ys, n_classes_total)
    n_cells_root = cells.shape[0]
    out = np.empty(max(1, n_cells_root), dtype=np.float64)  # Intentional float64: MDLP cut points at the production binning width
    n_out = 0
    cap = 2 * max_depth + 8
    st_s = np.empty(cap, dtype=np.int64)
    st_e = np.empty(cap, dtype=np.int64)
    st_d = np.empty(cap, dtype=np.int64)
    st_s[0] = 0
    st_e[0] = n_cells_root
    st_d[0] = 0
    top = 1 if n_cells_root > 0 else 0
    present = np.zeros(n_classes_total, dtype=np.bool_)
    while top > 0:
        top -= 1
        s = st_s[top]
        e = st_e[top]
        depth = st_d[top]
        n_total = 0
        n_cls = 0
        for k in range(n_classes_total):
            tot = 0
            for g in range(s, e):
                tot += counts[g, k]
            present[k] = tot > 0
            if tot > 0:
                n_cls += 1
            n_total += tot
        if n_total < 2 * min_split_size or depth >= max_depth or e - s < 2:
            continue
        if n_cls <= 1:
            continue
        if n_cls == n_classes_total:
            counts_c = counts[s:e]
        else:
            counts_c = np.empty((e - s, n_cls), dtype=np.int64)
            kk = 0
            for k in range(n_classes_total):
                if present[k]:
                    for g in range(s, e):
                        counts_c[g - s, kk] = counts[g, k]
                    kk += 1
        lo_arr, hi_arr = _group_bounds(counts_c)
        best_cell, gain, n_cand = _grouped_best_split_tab_njit(counts_c, lo_arr, hi_arr, min_split_size, log_tab)
        if best_cell < 0 or gain <= 0.0:
            continue
        if n_total >= analytic_min_n and (float(n_total) / max(1.0, 2.0 * n_cls)) >= analytic_min_cell:
            p_value = min(1.0, _analytic_p_value(gain, n_total, n_cls) * max(1, n_cand))
            accepted = p_value < alpha
        else:
            atom_cell, atom_size, atom_label, stratum_start = _null_atoms_njit(counts_c)
            if par_null and atom_label.shape[0] >= PAR_NULL_MIN_ATOMS:  # the caller is not itself a parallel loop over columns
                null_gains = _unit_permutation_null_tab_par_njit(
                    atom_cell, atom_size, atom_label, stratum_start, e - s, n_cls, min_split_size, n_permutations, seed + depth * 7919 + best_cell, log_tab
                )
            else:
                null_gains = _unit_permutation_null_tab_njit(
                    atom_cell, atom_size, atom_label, stratum_start, e - s, n_cls, min_split_size, n_permutations, seed + depth * 7919 + best_cell, log_tab
                )
            null_gains.sort()
            q_idx = max(0, min(math.ceil((1.0 - alpha) * n_permutations) - 1, n_permutations - 1))
            accepted = gain > null_gains[q_idx]
        if not accepted:
            continue
        out[n_out] = _edge_between(cells[s + best_cell], cells[s + best_cell + 1])
        n_out += 1
        st_s[top] = s
        st_e[top] = s + best_cell + 1
        st_d[top] = depth + 1
        top += 1
        st_s[top] = s + best_cell + 1
        st_e[top] = e
        st_d[top] = depth + 1
        top += 1
    cuts: np.ndarray = out[:n_out].copy()
    cuts.sort()
    return cuts


@njit(cache=True, nogil=True, inline="always")
def _split_entropy_sums(left: np.ndarray, total: np.ndarray, log_tab: np.ndarray) -> tuple[float, float]:
    """``(sum of c log c over the left class counts, the same over the right ones)`` of a cut, the classes absent from the node skipped, in class order."""
    s_left = 0.0
    s_right = 0.0
    for k in range(total.shape[0]):
        if total[k] == 0:
            continue
        c = left[k]
        if c > 0:
            s_left += float(c) * log_tab[c]
        r = total[k] - c
        if r > 0:
            s_right += float(r) * log_tab[r]
    return s_left, s_right


@njit(cache=True, nogil=True)
def _general_root_scan(xs: np.ndarray, ys: np.ndarray, total: np.ndarray, min_split_size: int, log_tab: np.ndarray, h_full: float, margin: float) -> tuple[float, int, int]:
    """``(best gain, candidates, cells)`` of the root of the sorted column over any number of classes: the cells as they complete, a cut between two cells a candidate when the largest label of the cell
    before it differs from the smallest of the cell after it and both sides keep ``min_split_size`` rows. Candidates are ranked by ``n_total * h_split`` without its three divisions; only a cut within
    ``margin`` of the best rank so far gets the exact gain (the rank and ``n_total * h_split`` differ by the rounding of a few operations on terms below n log n, 2e-8 at 100000 rows; the margin is a
    thousand times that, so the cut with the best exact gain is always within it of the best rank)."""
    n = xs.shape[0]
    n_classes_total = total.shape[0]
    n_total = float(n)
    left = np.zeros(n_classes_total, dtype=np.int64)
    cell = np.zeros(n_classes_total, dtype=np.int64)
    n_left_i = 0
    best_gain = -1e300
    best_score = 1e300
    n_cand = 0
    n_cells = 0
    hi_prev = -1
    i = 0
    while i < n:
        j = i
        lo_cur = ys[i]
        hi_cur = ys[i]
        while True:
            lab = ys[j]
            cell[lab] += 1
            lo_cur = min(lo_cur, lab)
            hi_cur = max(hi_cur, lab)
            if j == n - 1 or xs[j + 1] != xs[j]:
                break
            j += 1
        n_right_i = n - n_left_i
        if n_cells > 0 and n_left_i >= min_split_size and n_right_i >= min_split_size and hi_prev != lo_cur:
            n_cand += 1
            s_left, s_right = _split_entropy_sums(left, total, log_tab)
            n_left = float(n_left_i)
            n_right = float(n_right_i)
            score = n_left * log_tab[n_left_i] - s_left + n_right * log_tab[n_right_i] - s_right
            if score <= best_score + margin:
                best_score = min(best_score, score)
                h_split = (n_left * (log_tab[n_left_i] - s_left / n_left) + n_right * (log_tab[n_right_i] - s_right / n_right)) / n_total
                best_gain = max(best_gain, h_full - h_split)
        for k in range(lo_cur, hi_cur + 1):
            left[k] += cell[k]
            n_left_i += cell[k]
            cell[k] = 0
        hi_prev = hi_cur
        n_cells += 1
        i = j + 1
    return best_gain, n_cand, n_cells


@njit(cache=True, nogil=True)
def _two_class_root_scan(xs: np.ndarray, ys: np.ndarray, t1: int, min_split_size: int, log_tab: np.ndarray, h_full: float, margin: float) -> tuple[float, int, int]:
    """``(best gain, candidates, cells)`` of the root scan of :func:`mdlp_weighted_root_rejects_tab` for labels 0 / 1 with both classes present: the same cells, candidates, products and sums in the same
    order (so the same bits), with the class-1 count of a cell summed directly instead of a per-class count array walked over the cell's label range (1.69 against 1.02 ms a continuous 100000-row column)."""
    n = xs.shape[0]
    n_total = float(n)
    best_gain = -1e300
    best_score = 1e300
    n_cand = 0
    n_cells = 0
    l1 = 0
    hi_prev = -1
    i = 0
    while i < n:
        j = i
        lab = ys[i]
        lo_cur = lab
        hi_cur = lab
        c1 = np.int64(lab)  # an int8 label vector must not count a cell's class-1 rows in int8
        while j < n - 1 and xs[j + 1] == xs[j]:
            j += 1
            lab = ys[j]
            c1 += lab
            lo_cur = min(lo_cur, lab)
            hi_cur = max(hi_cur, lab)
        nl = i
        nr = n - nl
        if n_cells > 0 and nl >= min_split_size and nr >= min_split_size and hi_prev != lo_cur:
            n_cand += 1
            l0 = nl - l1
            r1 = t1 - l1
            r0 = nr - r1
            s_left = 0.0
            s_right = 0.0
            if l0 > 0:
                s_left += float(l0) * log_tab[l0]
            if r0 > 0:
                s_right += float(r0) * log_tab[r0]
            if l1 > 0:
                s_left += float(l1) * log_tab[l1]
            if r1 > 0:
                s_right += float(r1) * log_tab[r1]
            n_left = float(nl)
            n_right = float(nr)
            score = n_left * log_tab[nl] - s_left + n_right * log_tab[nr] - s_right
            if score <= best_score + margin:
                if score < best_score:
                    best_score = score
                h_split = (n_left * (log_tab[nl] - s_left / n_left) + n_right * (log_tab[nr] - s_right / n_right)) / n_total
                gain = h_full - h_split
                if gain > best_gain:
                    best_gain = gain
        l1 += int(c1)
        hi_prev = hi_cur
        n_cells += 1
        i = j + 1
    return best_gain, n_cand, n_cells


@njit(cache=True, nogil=True)
def _root_rejected(best_gain: float, n_cand: int, n_cells: int, n: int, n_cls: int, alpha: float, analytic_min_n: int, analytic_min_cell: float) -> bool:
    """The root scan's verdict: rejected without a candidate cut or a positive gain, else by the analytic test where it applies; ``False`` when the permutation null decides."""
    if n_cells < 2 or n_cand == 0 or best_gain <= 0.0:
        return True
    if n >= analytic_min_n and (float(n) / max(1.0, 2.0 * n_cls)) >= analytic_min_cell:
        p_value = min(1.0, _analytic_p_value(best_gain, n, n_cls) * max(1, n_cand))
        return not (p_value < alpha)
    return False


@njit(cache=True, nogil=True)
def mdlp_weighted_root_rejects_tab(
    xs: np.ndarray, ys: np.ndarray, n_classes_total: int, min_split_size: int, max_depth: int, alpha: float, analytic_min_n: int, analytic_min_cell: float, log_tab: np.ndarray
) -> bool:
    """Whether ``mdlp_weighted_cuts_presorted_tab`` of this sorted column returns no cut because its root is not split, decided in one streaming pass over ``xs`` / ``ys`` (any integer label dtype).

    The root's best cut is searched over the cells as they complete, with the integer counts and the ``log_tab`` arithmetic of ``_grouped_best_split_tab_njit``, so the gain and the candidate count
    are that kernel's bits; the root is rejected the way the kernel rejects it (too few rows, one class, no admissible cut, no gain, or the analytic test). ``False`` when the root is accepted or needs
    the permutation null: the caller then runs the full search. Most columns of a wide frame stop at an analytically rejected root, and the full search built the cell values, an ``(n_cells, classes)``
    count matrix and the class bounds of every cell first (4 MB at 100000 rows): with eight edge workers those writes, not the arithmetic, bounded the edge stage. Labels 0 / 1 take :func:`_two_class_root_scan`, the others :func:`_general_root_scan`."""
    n = xs.shape[0]
    if n == 0 or max_depth <= 0 or n < 2 * min_split_size:
        return True
    total = np.zeros(n_classes_total, dtype=np.int64)
    for i in range(n):
        total[ys[i]] += 1
    n_cls = 0
    s_full = 0.0
    for k in range(n_classes_total):
        if total[k] > 0:
            n_cls += 1
            s_full += float(total[k]) * log_tab[total[k]]
    if n_cls <= 1:
        return True
    n_total = float(n)
    h_full = log_tab[n] - s_full / n_total
    if h_full <= 0.0:
        return True
    margin = 1e-11 * n_total * (log_tab[n] + 1.0)
    if n_classes_total == 2:
        best_gain, n_cand, n_cells = _two_class_root_scan(xs, ys, int(total[1]), min_split_size, log_tab, h_full, margin)
    else:
        best_gain, n_cand, n_cells = _general_root_scan(xs, ys, total, min_split_size, log_tab, h_full, margin)
    return bool(_root_rejected(best_gain, n_cand, n_cells, n, n_cls, alpha, analytic_min_n, analytic_min_cell))


@njit(cache=True, nogil=True, inline="always")
def _class_totals(total: np.ndarray) -> tuple[int, float, float]:
    """Number of present classes, the row total and the sum of ``x log x`` over the class counts of ``total``."""
    n_cls = 0
    n_total = 0.0
    s_full = 0.0
    for k in range(total.shape[0]):
        if total[k] > 0:
            n_cls += 1
        n_total += float(total[k])
        s_full += _xlogx_count(float(total[k]))
    return n_cls, n_total, s_full


@njit(cache=True, nogil=True, inline="always")
def _cell_label_range(cell: np.ndarray) -> tuple[int, int]:
    """Smallest and largest class present in one cell's counts (``-1, -1`` for an empty cell)."""
    lo = -1
    hi = -1
    for k in range(cell.shape[0]):
        if cell[k] > 0:
            if lo < 0:
                lo = k
            hi = k
    return lo, hi


@njit(cache=True, nogil=True, inline="always")
def _split_entropy(left: np.ndarray, total: np.ndarray, n_left: float, n_right: float, n_total: float) -> float:
    """Row-weighted class entropy of the two sides of a split, with the arithmetic of ``_grouped_best_split_njit``."""
    s_left = 0.0
    s_right = 0.0
    for k in range(total.shape[0]):
        s_left += _xlogx_count(left[k])
        s_right += _xlogx_count(float(total[k]) - left[k])
    h: float = (n_left * (math.log(n_left) - s_left / n_left) + n_right * (math.log(n_right) - s_right / n_right)) / n_total
    return h


@njit(cache=True, nogil=True)
def _weighted_root_accepts_one(
    order_col: np.ndarray, tie_col: np.ndarray, y_b: np.ndarray, total: np.ndarray, min_split_size: int, alpha: float, analytic_min_n: int, analytic_min_cell: float
) -> bool:
    """The root verdict of ``mdlp_weighted_cuts_presorted`` for one column (sorted order ``order_col``, ``tie_col[i]`` set when sorted rows ``i`` and ``i + 1`` are equal) under the labels ``y_b``.

    The cells are streamed instead of built: a boundary is scored when the next cell is complete (its smallest label decides whether the boundary is a class boundary), with the left totals of
    ``_grouped_best_split_njit`` and its arithmetic, so the gain and the candidate count are that kernel's. ``True`` also when the analytic test does not apply: the caller then runs the full search."""
    n = order_col.shape[0]
    n_cls_total = total.shape[0]
    n_cls, n_total, s_full = _class_totals(total)
    if n < 2 * min_split_size or n_cls <= 1:
        return False
    h_full = math.log(n_total) - s_full / n_total
    if h_full <= 0.0:
        return False
    left = np.zeros(n_cls_total, dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    cell = np.zeros(n_cls_total, dtype=np.int64)
    n_left = 0.0
    best_gain = -1e300
    n_cand = 0
    n_cells = 0
    hi_prev = -1
    i = 0
    while i < n:
        j = i
        while True:
            cell[y_b[order_col[j]]] += 1
            if j == n - 1 or tie_col[j] == 0:
                break
            j += 1
        lo_cur, hi_cur = _cell_label_range(cell)
        if n_cells > 0:
            n_right = n_total - n_left
            if n_left >= min_split_size and n_right >= min_split_size and n_left > 0.0 and n_right > 0.0 and hi_prev != lo_cur:
                n_cand += 1
                gain = h_full - _split_entropy(left, total, n_left, n_right, n_total)
                if gain > best_gain:
                    best_gain = gain
        for k in range(n_cls_total):
            left[k] += cell[k]
            n_left += cell[k]
            cell[k] = 0
        hi_prev = hi_cur
        n_cells += 1
        i = j + 1
    if n_cand == 0 or best_gain <= 0.0:
        return False
    if not (n_total >= analytic_min_n and (n_total / max(1.0, 2.0 * n_cls)) >= analytic_min_cell):
        return True
    p_value = min(1.0, _analytic_p_value(best_gain, int(n_total), n_cls) * max(1, n_cand))
    return bool(p_value < alpha)


@njit(cache=True, nogil=True, parallel=True)
def weighted_root_accepts(
    order: np.ndarray, tie: np.ndarray, y_perm: np.ndarray, slots: np.ndarray, n_classes_total: int, min_split_size: int, alpha: float, analytic_min_n: int, analytic_min_cell: float
) -> np.ndarray:
    """``(permutations, len(slots))`` root verdicts of the weighted-cell search for the columns ``slots`` of ``order`` / ``tie`` (the device route's sort order and tie flags) under every row of ``y_perm``."""
    n_perm = y_perm.shape[0]
    out = np.zeros((n_perm, slots.shape[0]), dtype=np.bool_)
    total = np.zeros(n_classes_total, dtype=np.int64)
    for i in range(y_perm.shape[1]):
        total[y_perm[0, i]] += 1  # every row of ``y_perm`` is a permutation of the same labels
    for b in prange(n_perm):
        for t in range(slots.shape[0]):
            s = slots[t]
            out[b, t] = _weighted_root_accepts_one(order[s], tie[s], y_perm[b], total, min_split_size, alpha, analytic_min_n, analytic_min_cell)
    return out
