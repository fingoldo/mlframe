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
from numba import njit

from ._mdlp_weighted_groups import _group_bounds, _grouped_best_split_njit, _unit_permutation_null_njit
from ._numba_utils_cross_module import _analytic_p_value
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
def _null_atoms_njit(counts_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``_mdlp_weighted_groups._null_atoms``: a single-class cell is one atom of its whole weight, a mixed cell one size-1 atom per row (classes ascending); atoms stably sorted by size, with the
    boundaries of the equal-size strata."""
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
    order = np.argsort(size, kind="mergesort")
    atom_cell = cell[order]
    atom_size = size[order]
    atom_label = label[order]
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
    return atom_cell, atom_size, atom_label, stratum_start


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
