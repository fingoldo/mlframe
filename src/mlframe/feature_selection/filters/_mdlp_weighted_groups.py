"""Weighted-count MDLP cut search for the default (significance-validated) path.

Each distinct ``x`` value is one cell holding a per-class count row ``C[g, :]``: the weight of the ``(x, y)`` pairs at that value. Every ``(x, y)`` pair carries
its multiplicity as a weight, so tied values contribute their true class proportions. The search over the cell boundaries and the MDL significance test use the
weighted counts. The weighted scan equals a scan over the expanded (repeated-row) data sorted by ``(x, y)``: a candidate lies between two cells, its left and
right sizes are the weighted totals, and it is a class boundary iff the largest label of the left cell differs from the smallest label of the right cell.

The permutation null shuffles the expanded label vector while keeping each row's ``x`` cell fixed, so the null is the expanded-data
null by construction and the observed statistic and the null see the same data.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from numba import njit, prange

from ._analytic_mi_null import analytic_mi_null, analytic_null_applicable
from ._numba_utils_mt19937 import MT_N, mt_seed, mt_shuffle_range
from ._numba_utils_split_edge import _edge_between

logger = logging.getLogger(__name__)


@njit(nogil=True, cache=True)
def _group_bounds(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smallest and largest class with a positive weight in each cell row of ``counts`` (``-1`` for an empty row)."""
    n_cells, n_cls = counts.shape
    lo_arr = np.empty(n_cells, dtype=np.int64)
    hi_arr = np.empty(n_cells, dtype=np.int64)
    for g in range(n_cells):
        lo = -1
        hi = -1
        for k in range(n_cls):
            if counts[g, k] > 0:
                if lo < 0:
                    lo = k
                hi = k
        lo_arr[g] = lo
        hi_arr[g] = hi
    return lo_arr, hi_arr


@njit(nogil=True, cache=True)
def _xlogx_count(c: float) -> float:
    """``c * log(c)`` with the ``0 * log 0 = 0`` convention."""
    return c * math.log(c) if c > 0.0 else 0.0


@njit(nogil=True, cache=True)
def _grouped_best_split_njit(counts: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray, min_split_size: int) -> tuple[int, float, int]:
    """Best weighted cut between two adjacent cells: ``(best_cell, best_gain, n_candidates)``.

    ``best_cell`` is the index ``g`` of the cell after which the cut falls (left = cells ``0..g``), ``-1`` when no admissible cut exists.
    ``best_gain`` is the entropy reduction in nats normalised by the total weight, as ``_mdlp_best_split_njit`` reports it.
    ``n_candidates`` counts the admissible class-boundary cuts (the multiplicity used by the analytic correction).
    """
    n_cells, n_cls = counts.shape
    total = np.zeros(n_cls, dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    for g in range(n_cells):
        for k in range(n_cls):
            total[k] += counts[g, k]
    n_total = 0.0
    s_full = 0.0
    for k in range(n_cls):
        n_total += total[k]
        s_full += _xlogx_count(total[k])
    if n_cells < 2 or n_total < 2.0 * min_split_size or n_total <= 0.0:
        return -1, -1.0, 0
    h_full = math.log(n_total) - s_full / n_total
    if h_full <= 0.0:
        return -1, -1.0, 0
    left = np.zeros(n_cls, dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    n_left = 0.0
    best_gain = -1e300
    best_cell = -1
    n_cand = 0
    for g in range(n_cells - 1):
        for k in range(n_cls):
            left[k] += counts[g, k]
            n_left += counts[g, k]
        n_right = n_total - n_left
        if n_left < min_split_size or n_right < min_split_size or n_left <= 0.0 or n_right <= 0.0:
            continue
        # Class boundary only: the last label of cell g and the first label of cell g+1 (expanded order sorts ties by label) must differ.
        if hi_arr[g] == lo_arr[g + 1]:
            continue
        n_cand += 1
        s_left = 0.0
        s_right = 0.0
        for k in range(n_cls):
            s_left += _xlogx_count(left[k])
            s_right += _xlogx_count(total[k] - left[k])
        h_split = (n_left * (math.log(n_left) - s_left / n_left) + n_right * (math.log(n_right) - s_right / n_right)) / n_total
        gain = h_full - h_split
        if gain > best_gain:
            best_gain = gain
            best_cell = g
    return best_cell, best_gain, n_cand


@njit(nogil=True, cache=True)
def build_log_table(m: int) -> np.ndarray:
    """``math.log(c)`` for the integer counts ``c = 0 .. m - 1`` (entry 0 is never read: a zero count contributes nothing)."""
    tab = np.zeros(max(1, m), dtype=np.float64)  # Intentional float64: the entropies are compared at double precision, as the computed logs were
    for c in range(1, m):
        tab[c] = math.log(c)
    return tab


@njit(nogil=True, cache=True)
def _grouped_best_split_tab_njit(counts: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray, min_split_size: int, log_tab: np.ndarray) -> tuple[int, float, int]:
    """``_grouped_best_split_njit`` reading ``log(c)`` of the integer counts from ``log_tab`` (``build_log_table`` of at least the node total plus one): the same products and sums in the same
    order, so the same bits, without the five or six ``log`` calls per candidate that were most of the search."""
    n_cells, n_cls = counts.shape
    total = np.zeros(n_cls, dtype=np.int64)
    for g in range(n_cells):
        for k in range(n_cls):
            total[k] += counts[g, k]
    n_total = 0.0
    s_full = 0.0
    for k in range(n_cls):
        n_total += float(total[k])
        if total[k] > 0:
            s_full += float(total[k]) * log_tab[total[k]]
    if n_cells < 2 or n_total < 2.0 * min_split_size or n_total <= 0.0:
        return -1, -1.0, 0
    h_full = log_tab[int(n_total)] - s_full / n_total
    if h_full <= 0.0:
        return -1, -1.0, 0
    left = np.zeros(n_cls, dtype=np.int64)
    n_left_i = 0
    n_total_i = int(n_total)
    best_gain = -1e300
    best_cell = -1
    n_cand = 0
    for g in range(n_cells - 1):
        for k in range(n_cls):
            left[k] += counts[g, k]
            n_left_i += counts[g, k]
        n_right_i = n_total_i - n_left_i
        if n_left_i < min_split_size or n_right_i < min_split_size or n_left_i <= 0 or n_right_i <= 0:
            continue
        if hi_arr[g] == lo_arr[g + 1]:
            continue
        n_cand += 1
        s_left = 0.0
        s_right = 0.0
        for k in range(n_cls):
            c = left[k]
            if c > 0:
                s_left += float(c) * log_tab[c]
            r = total[k] - c
            if r > 0:
                s_right += float(r) * log_tab[r]
        n_left = float(n_left_i)
        n_right = float(n_right_i)
        h_split = (n_left * (log_tab[n_left_i] - s_left / n_left) + n_right * (log_tab[n_right_i] - s_right / n_right)) / n_total
        gain = h_full - h_split
        if gain > best_gain:
            best_gain = gain
            best_cell = g
    return best_cell, best_gain, n_cand


_LOG_TABLE: np.ndarray = np.zeros(1, dtype=np.float64)  # Intentional float64: see build_log_table


def log_table(n: int) -> np.ndarray:
    """A ``build_log_table`` covering the counts ``0 .. n``, kept for the process and grown when a larger ``n`` comes (the columns of one frame share it: 0.8 MB at 100000 rows)."""
    global _LOG_TABLE
    tab = _LOG_TABLE
    if tab.shape[0] <= int(n):
        tab = build_log_table(max(int(n) + 1, 2 * tab.shape[0]))
        _LOG_TABLE = tab
    return tab


def _group_bounds_numpy(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numpy twin of ``_group_bounds``: smallest and largest positive class per cell row (``-1`` for an empty row)."""
    positive = counts > 0
    n_cls = counts.shape[1]
    has = positive.any(axis=1)
    lo_arr = np.where(has, positive.argmax(axis=1), -1).astype(np.int64)
    hi_arr = np.where(has, n_cls - 1 - positive[:, ::-1].argmax(axis=1), -1).astype(np.int64)
    return lo_arr, hi_arr


def _grouped_best_split_numpy(counts: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray, min_split_size: int) -> tuple[int, float, int]:
    """Numpy twin of ``_grouped_best_split_njit``: same ``(best_cell, best_gain, n_candidates)`` contract, vectorised over cuts."""
    n_cells = counts.shape[0]
    counts_f = counts.astype(np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    total = counts_f.sum(axis=0)
    n_total = float(total.sum())
    if n_cells < 2 or n_total < 2.0 * min_split_size or n_total <= 0.0:
        return -1, -1.0, 0
    s_full = float(np.where(total > 0.0, total * np.log(np.where(total > 0.0, total, 1.0)), 0.0).sum())
    h_full = math.log(n_total) - s_full / n_total
    if h_full <= 0.0:
        return -1, -1.0, 0
    left = np.cumsum(counts_f, axis=0)[:-1]
    right = total[None, :] - left
    n_left = left.sum(axis=1)
    n_right = n_total - n_left
    admissible = (n_left >= min_split_size) & (n_right >= min_split_size) & (n_left > 0.0) & (n_right > 0.0)
    admissible &= hi_arr[:-1] != lo_arr[1:]
    n_cand = int(admissible.sum())
    if n_cand == 0:
        return -1, -1.0, 0
    s_left = np.where(left > 0.0, left * np.log(np.where(left > 0.0, left, 1.0)), 0.0).sum(axis=1)
    s_right = np.where(right > 0.0, right * np.log(np.where(right > 0.0, right, 1.0)), 0.0).sum(axis=1)
    nl = np.where(admissible, n_left, 1.0)
    nr = np.where(admissible, n_right, 1.0)
    h_split = (nl * (np.log(nl) - s_left / nl) + nr * (np.log(nr) - s_right / nr)) / n_total
    gain = np.where(admissible, h_full - h_split, -np.inf)
    best_cell = int(np.argmax(gain))
    return best_cell, float(gain[best_cell]), n_cand


def _unit_permutation_null_numpy(
    atom_cell: np.ndarray,
    atom_size: np.ndarray,
    atom_label: np.ndarray,
    stratum_start: np.ndarray,
    n_cells: int,
    n_cls: int,
    min_split_size: int,
    n_permutations: int,
    seed: int,
) -> np.ndarray:
    """Numpy twin of ``_unit_permutation_null_njit``: identical RNG draws and swaps, with the count build and split scan vectorised.

    The Fisher-Yates draws of one stratum come from a single ``randint`` call with per-position upper bounds, which consumes the same stream as the scalar calls of
    the njit kernel. ``tests/training/feature_selection/test_mdlp_weighted_numpy_twin_equivalence.py`` checks the two agree on the null.
    """
    n_atoms = atom_label.shape[0]
    strata = [(int(stratum_start[s]), int(stratum_start[s + 1])) for s in range(stratum_start.shape[0] - 1)]
    if n_permutations <= 0 or n_atoms == 0:
        # Intentional float64: weights and null statistics accumulate in double precision
        return np.zeros(max(n_permutations, 0), dtype=np.float64)
    # Phase 1: the shuffles, one per permutation, in the njit kernel's draw order (seed, then one randint per stratum).
    labels = np.empty((n_permutations, n_atoms), dtype=np.int64)
    for p in range(n_permutations):
        np.random.seed(seed + p)
        work = atom_label.tolist()
        for lo, hi in strata:
            m = hi - lo
            if m <= 1:
                continue
            # Positions i = hi-1 .. lo+1 draw j in [lo, i]; the bounds are i-lo+1 = m, m-1, ..., 2.
            draws = np.random.randint(0, np.arange(m, 1, -1)).tolist()
            for t, i in enumerate(range(hi - 1, lo, -1)):
                j = lo + draws[t]
                work[i], work[j] = work[j], work[i]
        labels[p] = work
    # Phase 2: every permutation's count table in one bincount, then the split scan for all of them at once.
    perm = np.arange(n_permutations, dtype=np.int64)[:, None]
    flat = ((perm * n_cells + atom_cell[None, :n_atoms]) * n_cls + labels).ravel()
    # Intentional float64: weights and null statistics accumulate in double precision
    weights = np.broadcast_to(atom_size[:n_atoms].astype(np.float64), (n_permutations, n_atoms)).ravel()
    counts = np.rint(np.bincount(flat, weights=weights, minlength=n_permutations * n_cells * n_cls)).astype(np.int64)
    counts = counts.reshape(n_permutations, n_cells, n_cls)
    gains = _grouped_best_gain_batch(counts, int(min_split_size))
    return np.where(gains > 0.0, gains, 0.0)


def _grouped_best_gain_batch(counts: np.ndarray, min_split_size: int) -> np.ndarray:
    """Best admissible weighted cut gain for each of ``P`` count tables ``counts`` of shape ``(P, n_cells, n_cls)``.

    Batched form of :func:`_grouped_best_split_numpy`: the same admissibility rule (both sides at least ``min_split_size``, a class
    boundary between adjacent cells, a non-pure node), gain ``-1`` where no cut is admissible. Returns the gain per table.
    """
    n_perm, n_cells, n_cls = counts.shape
    gains = np.full(n_perm, -1.0)
    if n_cells < 2 or n_cls < 1:
        return gains
    cf = counts.astype(np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    total = cf.sum(axis=1)  # (P, K)
    n_total = total.sum(axis=1)  # (P,)
    n_safe = np.where(n_total > 0.0, n_total, 1.0)

    def _xlogx(c: np.ndarray) -> np.ndarray:
        """Xlogx."""
        return np.where(c > 0.0, c * np.log(np.where(c > 0.0, c, 1.0)), 0.0)

    s_full = _xlogx(total).sum(axis=1)
    h_full = np.log(n_safe) - s_full / n_safe
    valid = (n_total >= 2.0 * min_split_size) & (n_total > 0.0) & (h_full > 0.0)
    if not valid.any():
        return gains
    positive = cf > 0.0
    has = positive.any(axis=2)
    lo_arr = np.where(has, positive.argmax(axis=2), -1)  # (P, C)
    hi_arr = np.where(has, n_cls - 1 - positive[:, :, ::-1].argmax(axis=2), -1)
    left = np.cumsum(cf, axis=1)[:, :-1, :]  # (P, C-1, K)
    right = total[:, None, :] - left
    n_left = left.sum(axis=2)
    n_right = n_total[:, None] - n_left
    adm = (n_left >= min_split_size) & (n_right >= min_split_size) & (n_left > 0.0) & (n_right > 0.0)
    adm &= hi_arr[:, :-1] != lo_arr[:, 1:]
    adm &= valid[:, None]
    nl = np.where(adm, n_left, 1.0)
    nr = np.where(adm, n_right, 1.0)
    s_left = _xlogx(left).sum(axis=2)
    s_right = _xlogx(right).sum(axis=2)
    h_split = (nl * (np.log(nl) - s_left / nl) + nr * (np.log(nr) - s_right / nr)) / n_safe[:, None]
    gain = np.where(adm, h_full[:, None] - h_split, -np.inf)
    best = gain.max(axis=1)
    return np.where(adm.any(axis=1), best, -1.0)


def _use_jit_kernels() -> bool:
    """True when numba compiles the kernels; under ``NUMBA_DISABLE_JIT`` the numpy twins run instead."""
    import numba

    return not bool(numba.config.DISABLE_JIT)


def _group_bounds_dispatch(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group bounds dispatch."""
    return _group_bounds(counts) if _use_jit_kernels() else _group_bounds_numpy(counts)


def _grouped_best_split_dispatch(counts: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray, min_split_size: int) -> tuple[int, float, int]:
    """Grouped best split dispatch."""
    if _use_jit_kernels():
        k_best, gain, n_left = _grouped_best_split_njit(counts, lo_arr, hi_arr, min_split_size)
        return int(k_best), float(gain), int(n_left)
    return _grouped_best_split_numpy(counts, lo_arr, hi_arr, min_split_size)


def _unit_permutation_null_dispatch(*args) -> np.ndarray:
    """Unit permutation null dispatch."""
    if _use_jit_kernels():
        return np.asarray(_unit_permutation_null_njit(*args))
    return _unit_permutation_null_numpy(*args)


def _null_atoms(counts_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Atoms of the permutation null for a node's ``(n_cells, n_classes)`` weighted counts, sorted by size, with stratum boundaries.

    A cell holding a single class is one atom carrying all its rows, so an exact duplicate block keeps its label as one piece. A mixed
    cell is expanded into size-1 atoms, one per row, which is the expanded-row shuffle for the classes that actually interleave.
    Returns ``(atom_cell, atom_size, atom_label, stratum_start)``; ``stratum_start`` bounds the runs of equal atom size.
    """
    cells: list[int] = []
    sizes: list[int] = []
    labels: list[int] = []
    for g in range(counts_c.shape[0]):
        present = np.flatnonzero(counts_c[g])
        if present.size == 1:
            cells.append(g)
            sizes.append(int(counts_c[g, present[0]]))
            labels.append(int(present[0]))
            continue
        for k in present:
            for _ in range(int(counts_c[g, k])):
                cells.append(g)
                sizes.append(1)
                labels.append(int(k))
    atom_cell = np.asarray(cells, dtype=np.int64)
    atom_size = np.asarray(sizes, dtype=np.int64)
    atom_label = np.asarray(labels, dtype=np.int64)
    order = np.argsort(atom_size, kind="stable")
    atom_cell, atom_size, atom_label = atom_cell[order], atom_size[order], atom_label[order]
    stratum_start = np.concatenate(([0], np.flatnonzero(np.diff(atom_size)) + 1, [atom_size.shape[0]])).astype(np.int64)
    return atom_cell, atom_size, atom_label, stratum_start


@njit(nogil=True, cache=True)
def _unit_permutation_null_njit(
    atom_cell: np.ndarray,
    atom_size: np.ndarray,
    atom_label: np.ndarray,
    stratum_start: np.ndarray,
    n_cells: int,
    n_cls: int,
    min_split_size: int,
    n_permutations: int,
    seed: int,
) -> np.ndarray:
    """Null best-split gains: shuffle the labels of the atoms within each equal-size stratum, each atom keeping its cell and size.

    Permuting within strata keeps the number of atoms of every (size, label) pair, hence each class's total weight and the cell totals.
    Shuffling every row independently would turn a pure duplicate block into mixed rows, and the null would accept spurious cuts.
    """
    out = np.zeros(n_permutations, dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    n_atoms = atom_label.shape[0]
    work = atom_label.copy()
    counts = np.zeros((n_cells, n_cls), dtype=np.int64)
    for p in range(n_permutations):
        np.random.seed(seed + p)
        work[:] = atom_label
        for s in range(stratum_start.shape[0] - 1):
            lo = stratum_start[s]
            for i in range(stratum_start[s + 1] - 1, lo, -1):
                j = lo + np.random.randint(0, i - lo + 1)
                tmp = work[i]
                work[i] = work[j]
                work[j] = tmp
        counts[:, :] = 0
        for a in range(n_atoms):
            counts[atom_cell[a], work[a]] += atom_size[a]
        lo_arr, hi_arr = _group_bounds(counts)
        _, gain, _ = _grouped_best_split_njit(counts, lo_arr, hi_arr, min_split_size)
        out[p] = gain if gain > 0.0 else 0.0
    return out


@njit(nogil=True, cache=True)
def _onehot_best_split_tab_njit(cell_label: np.ndarray, cell_size: np.ndarray, total: np.ndarray, min_split_size: int, log_tab: np.ndarray) -> float:
    """The gain ``_grouped_best_split_tab_njit`` gives for counts in which cell ``g`` holds ``cell_size[g]`` rows of the one class ``cell_label[g]`` (``total`` the class totals), read
    from the two arrays instead of an ``(n_cells, n_classes)`` matrix: the same integer counts, products and sums in the same order, so the same bits."""
    n_cells = cell_label.shape[0]
    n_cls = total.shape[0]
    n_total = 0.0
    s_full = 0.0
    for k in range(n_cls):
        n_total += float(total[k])
        if total[k] > 0:
            s_full += float(total[k]) * log_tab[total[k]]
    if n_cells < 2 or n_total < 2.0 * min_split_size or n_total <= 0.0:
        return -1.0
    h_full = log_tab[int(n_total)] - s_full / n_total
    if h_full <= 0.0:
        return -1.0
    left = np.zeros(n_cls, dtype=np.int64)
    n_left_i = 0
    n_total_i = int(n_total)
    best_gain = -1e300
    for g in range(n_cells - 1):
        left[cell_label[g]] += cell_size[g]
        n_left_i += cell_size[g]
        n_right_i = n_total_i - n_left_i
        if n_left_i < min_split_size or n_right_i < min_split_size or n_left_i <= 0 or n_right_i <= 0:
            continue
        if cell_label[g] == cell_label[g + 1]:
            continue
        s_left = 0.0
        s_right = 0.0
        for k in range(n_cls):
            c = left[k]
            if c > 0:
                s_left += float(c) * log_tab[c]
            r = total[k] - c
            if r > 0:
                s_right += float(r) * log_tab[r]
        n_left = float(n_left_i)
        n_right = float(n_right_i)
        h_split = (n_left * (log_tab[n_left_i] - s_left / n_left) + n_right * (log_tab[n_right_i] - s_right / n_right)) / n_total
        gain = h_full - h_split
        if gain > best_gain:
            best_gain = gain
    return best_gain


@njit(nogil=True, cache=True)
def _null_gain_tab_one(
    p: int, atom_cell: np.ndarray, atom_size: np.ndarray, atom_label: np.ndarray, stratum_start: np.ndarray, n_cells: int, min_split_size: int, seed: int, log_tab: np.ndarray, total: np.ndarray,
    work: np.ndarray, mt: np.ndarray, cell_label: np.ndarray, cell_size: np.ndarray, counts: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray,
) -> float:
    """The null gain of permutation ``p`` (floored at zero), in the caller's scratch: ``cell_label`` / ``cell_size`` sized ``n_cells`` when every cell holds one atom (``cell_size`` filled), else
    ``counts`` / ``lo_arr`` / ``hi_arr`` sized ``n_cells``."""
    n_atoms = atom_label.shape[0]
    n_cls = total.shape[0]
    idx = mt_seed(mt, seed + p)
    work[:] = atom_label
    for s in range(stratum_start.shape[0] - 1):
        idx = mt_shuffle_range(work, stratum_start[s], stratum_start[s + 1], mt, idx)
    if n_atoms == n_cells:
        for a in range(n_atoms):
            cell_label[atom_cell[a]] = work[a]
        gain = _onehot_best_split_tab_njit(cell_label, cell_size, total, min_split_size, log_tab)
    else:
        counts[:, :] = 0
        for a in range(n_atoms):
            counts[atom_cell[a], work[a]] += atom_size[a]
        for g in range(n_cells):
            lo_k = -1
            hi_k = -1
            for k in range(n_cls):
                if counts[g, k] > 0:
                    if lo_k < 0:
                        lo_k = k
                    hi_k = k
            lo_arr[g] = lo_k
            hi_arr[g] = hi_k
        _, gain, _ = _grouped_best_split_tab_njit(counts, lo_arr, hi_arr, min_split_size, log_tab)
    return gain if gain > 0.0 else 0.0


@njit(nogil=True, cache=True)
def _null_scratch(atom_cell: np.ndarray, atom_size: np.ndarray, atom_label: np.ndarray, n_cells: int, n_cls: int) -> tuple:
    """``(work, mt, cell_label, cell_size, counts, lo_arr, hi_arr)``: one permutation's scratch for :func:`_null_gain_tab_one`."""
    n_atoms = atom_label.shape[0]
    work = atom_label.copy()
    mt = np.empty(MT_N, dtype=np.int64)
    if n_atoms == n_cells:
        cell_label = np.empty(n_cells, dtype=np.int64)
        cell_size = np.empty(n_cells, dtype=np.int64)
        for a in range(n_atoms):
            cell_size[atom_cell[a]] = atom_size[a]
        return work, mt, cell_label, cell_size, np.zeros((0, n_cls), dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return work, mt, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.zeros((n_cells, n_cls), dtype=np.int64), np.empty(n_cells, dtype=np.int64), np.empty(n_cells, dtype=np.int64)


@njit(nogil=True, cache=True)
def _null_class_totals(atom_size: np.ndarray, atom_label: np.ndarray, n_cls: int) -> np.ndarray:
    """Class totals of the node: every permutation moves labels between atoms of one size, so they do not change."""
    total = np.zeros(n_cls, dtype=np.int64)
    for a in range(atom_label.shape[0]):
        total[atom_label[a]] += atom_size[a]
    return total


@njit(nogil=True, cache=True)
def _unit_permutation_null_tab_njit(
    atom_cell: np.ndarray,
    atom_size: np.ndarray,
    atom_label: np.ndarray,
    stratum_start: np.ndarray,
    n_cells: int,
    n_cls: int,
    min_split_size: int,
    n_permutations: int,
    seed: int,
    log_tab: np.ndarray,
) -> np.ndarray:
    """``_unit_permutation_null_njit`` with the same gains, bit for bit, at about half the cost.

    The split search reads ``log`` of the counts from ``log_tab`` (``build_log_table`` covering the node total; ``_grouped_best_split_tab_njit`` gives the gains of ``_grouped_best_split_njit``):
    the logs were most of a small node's null, 15 scans of up to 25000 cells with five or six ``log`` calls per candidate cut. The shuffles draw from a local copy of numba's generator
    (``_numba_utils_mt19937``: the same swaps, without the thread-local state lookup of every ``np.random.randint``). When every cell holds one atom (a column without ties inside a mixed cell, the
    usual continuous column) a permutation is scanned from the atoms' labels directly, without building the count matrix."""
    out = np.zeros(n_permutations, dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    total = _null_class_totals(atom_size, atom_label, n_cls)
    work, mt, cell_label, cell_size, counts, lo_arr, hi_arr = _null_scratch(atom_cell, atom_size, atom_label, n_cells, n_cls)
    for p in range(n_permutations):
        out[p] = _null_gain_tab_one(p, atom_cell, atom_size, atom_label, stratum_start, n_cells, min_split_size, seed, log_tab, total, work, mt, cell_label, cell_size, counts, lo_arr, hi_arr)
    return out


@njit(nogil=True, cache=True, parallel=True)
def _unit_permutation_null_tab_par_njit(
    atom_cell: np.ndarray,
    atom_size: np.ndarray,
    atom_label: np.ndarray,
    stratum_start: np.ndarray,
    n_cells: int,
    n_cls: int,
    min_split_size: int,
    n_permutations: int,
    seed: int,
    log_tab: np.ndarray,
) -> np.ndarray:
    """:func:`_unit_permutation_null_tab_njit` with the permutations spread over the threads (each has its own seed and scratch, so the gains are the same). A column with a real signal splits into
    nodes small enough for the null at every level below the analytic size: 140 ms of nulls on one thread for a 100000-row column, the last worker of an edge call running alone while the others idled."""
    out = np.zeros(n_permutations, dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    total = _null_class_totals(atom_size, atom_label, n_cls)
    for p in prange(n_permutations):
        work, mt, cell_label, cell_size, counts, lo_arr, hi_arr = _null_scratch(atom_cell, atom_size, atom_label, n_cells, n_cls)
        out[p] = _null_gain_tab_one(p, atom_cell, atom_size, atom_label, stratum_start, n_cells, min_split_size, seed, log_tab, total, work, mt, cell_label, cell_size, counts, lo_arr, hi_arr)
    return out


#: Atoms from which a node's null is spread over the threads (below it one thread finishes the 15 permutations in about a millisecond, less than the cost of waking the others).
PAR_NULL_MIN_ATOMS = 2048


def class_count_matrix(x_sorted: np.ndarray, y_compact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(cell_values, counts)``: the distinct values of the sorted ``x_sorted`` and the ``(n_cells, n_classes)`` weighted class counts of each.

    ``y_compact`` holds labels ``0..K-1``. The weight of a cell and class is the number of rows with that ``x`` and label, i.e. the multiplicity
    of the ``(x, y)`` pair in the expanded data.
    """
    x = np.ascontiguousarray(x_sorted, dtype=np.float64)  # Intentional float64: exact statistic/count accumulator, kept in double
    y = np.asarray(y_compact, dtype=np.int64)
    n = x.shape[0]
    is_new = np.empty(n, dtype=np.bool_)
    is_new[0] = True
    is_new[1:] = x[1:] != x[:-1]
    cell_of_row = np.cumsum(is_new) - 1
    n_cells = int(cell_of_row[-1]) + 1
    n_cls = int(y.max()) + 1 if n else 0
    flat = np.bincount(cell_of_row * n_cls + y, minlength=n_cells * n_cls)
    counts = flat.reshape(n_cells, n_cls).astype(np.int64)
    cell_values: np.ndarray = x[is_new]
    return cell_values, counts


def _split_weighted_node(
    cells: np.ndarray,
    counts: np.ndarray,
    depth: int,
    *,
    min_split_size: int,
    max_depth: int,
    alpha: float,
    n_permutations: int,
    seed: int,
    bonferroni: bool,
    splits: list[float],
) -> None:
    """Recursive significance-gated split of one node given its cell values and weighted class counts (cell order = x order)."""
    n_total = int(counts.sum())
    if n_total < 2 * min_split_size or depth >= max_depth or cells.shape[0] < 2:
        return
    present = counts.sum(axis=0) > 0
    counts_c = np.ascontiguousarray(counts[:, present])
    n_cls = int(counts_c.shape[1])
    if n_cls <= 1:
        return
    lo_arr, hi_arr = _group_bounds_dispatch(counts_c)
    best_cell, gain, n_cand = _grouped_best_split_dispatch(counts_c, lo_arr, hi_arr, int(min_split_size))
    if best_cell < 0 or gain <= 0.0:
        return
    alpha_node = alpha / (2.0**depth) if bonferroni else alpha
    if analytic_null_applicable(n_total, 2, n_cls):
        _, p_raw = analytic_mi_null(float(gain), n_total, 2, n_cls)
        p_value = min(1.0, p_raw * max(1, int(n_cand)))
        accept = p_value < alpha_node
    else:
        atom_cell, atom_size, atom_label, stratum_start = _null_atoms(counts_c)
        null_gains = _unit_permutation_null_dispatch(
            atom_cell,
            atom_size,
            atom_label,
            stratum_start,
            int(counts_c.shape[0]),
            n_cls,
            int(min_split_size),
            int(n_permutations),
            int(seed + depth * 7919 + best_cell),
        )
        null_gains.sort()
        q_idx = max(0, min(math.ceil((1.0 - alpha_node) * n_permutations) - 1, n_permutations - 1))
        # Same verdict as the batched permutation branch (``_mdlp_permutation_batch_njit``): accept when the observed gain exceeds the
        # ``(1 - alpha)`` quantile of the sorted null. The add-one p-value cannot fall below alpha for few permutations, so it is not the gate.
        threshold = float(null_gains[q_idx])
        accept = bool(gain > threshold)
    if not accept:
        return
    splits.append(float(_edge_between(float(cells[best_cell]), float(cells[best_cell + 1]))))
    _split_weighted_node(
        cells[: best_cell + 1],
        counts_c[: best_cell + 1],
        depth + 1,
        min_split_size=min_split_size,
        max_depth=max_depth,
        alpha=alpha,
        n_permutations=n_permutations,
        seed=seed,
        bonferroni=bonferroni,
        splits=splits,
    )
    _split_weighted_node(
        cells[best_cell + 1 :],
        counts_c[best_cell + 1 :],
        depth + 1,
        min_split_size=min_split_size,
        max_depth=max_depth,
        alpha=alpha,
        n_permutations=n_permutations,
        seed=seed,
        bonferroni=bonferroni,
        splits=splits,
    )


#: Largest label count the fused search takes: it sums every node over the label range, so a sparse range (labels 0 and 5000) would cost more than the compaction it skips.
_FUSED_MAX_CLASSES = 256


@njit(nogil=True, cache=True)
def _label_range(y: np.ndarray) -> tuple[int, int]:
    """Smallest and largest label of the non-empty ``y``."""
    lo = y[0]
    hi = y[0]
    for i in range(1, y.shape[0]):
        v = y[i]
        if v < lo:
            lo = v
        elif v > hi:
            hi = v
    return int(lo), int(hi)


def _fused_weighted_cuts(
    x_sorted: np.ndarray, y_sorted: np.ndarray, min_split_size: int, max_depth: int, alpha: float, n_permutations: int, seed: int, bonferroni: bool,
) -> "list[float] | None":
    """The cut points of :func:`mdlp_weighted_splits` from one njit call (``mdlp_weighted_cuts_presorted_tab``: the twin the honest null re-bins with, on a table of logs; ``test_mdlp_weighted_cuts_presorted_parity``
    checks the two agree), or ``None`` when it does not apply: Bonferroni depth correction, numba off, labels that are not small non-negative integers.

    The Python recursion pays an argsort-based label compaction, a double copy of the column and two numpy reductions per node; with the GIL held in those, eight edge workers kept five cores busy.
    """
    if bonferroni or not _use_jit_kernels():
        return None
    ys = np.asarray(y_sorted)
    xs = np.asarray(x_sorted)
    if ys.dtype.kind not in "iu" or xs.dtype.kind != "f" or ys.ndim != 1 or xs.shape != ys.shape:
        return None
    lo, hi = _label_range(ys)
    if lo < 0 or hi >= _FUSED_MAX_CLASSES:
        return None
    from ._analytic_mi_null import _min_expected_cell, analytic_null_min_n
    from ._numba_utils_mdlp_weighted import mdlp_weighted_cuts_presorted_tab, mdlp_weighted_root_rejects_tab

    xs = np.ascontiguousarray(xs)
    tab = log_table(int(xs.shape[0]))
    analytic_n, analytic_cell = int(analytic_null_min_n()), float(_min_expected_cell())
    # the root decided in one pass first: a rejected root (most columns of a wide frame) needs no cell matrix and no int64 copy of the labels
    if mdlp_weighted_root_rejects_tab(xs, np.ascontiguousarray(ys), hi + 1, int(min_split_size), int(max_depth), float(alpha), analytic_n, analytic_cell, tab):
        return []
    cuts = mdlp_weighted_cuts_presorted_tab(
        xs, np.ascontiguousarray(ys, dtype=np.int64), hi + 1, int(min_split_size), int(max_depth), float(alpha), int(n_permutations), int(seed), analytic_n, analytic_cell, tab, True,
    )
    out: list[float] = cuts.tolist()
    return out


def mdlp_weighted_splits(
    x_sorted: np.ndarray,
    y_sorted: np.ndarray,
    *,
    min_split_size: int,
    max_depth: int,
    alpha: float,
    n_permutations: int,
    seed: int,
    bonferroni: bool,
) -> list[float]:
    """Significance-gated MDLP cut points of the sorted ``x_sorted`` with labels ``y_sorted``, duplicates kept as weights (no row collapse).

    The host computes the weighted class counts from the sorted arrays itself, so a device-side duplicate collapse is not consumed here.
    """
    splits: list[float] = []
    if np.size(x_sorted) == 0:
        return splits
    fused = _fused_weighted_cuts(x_sorted, y_sorted, min_split_size, max_depth, alpha, n_permutations, seed, bonferroni)
    if fused is not None:
        return fused
    return mdlp_weighted_splits_recursive(
        x_sorted, y_sorted, min_split_size=min_split_size, max_depth=max_depth, alpha=alpha, n_permutations=n_permutations, seed=seed, bonferroni=bonferroni,
    )


def mdlp_weighted_splits_recursive(
    x_sorted: np.ndarray,
    y_sorted: np.ndarray,
    *,
    min_split_size: int,
    max_depth: int,
    alpha: float,
    n_permutations: int,
    seed: int,
    bonferroni: bool,
) -> list[float]:
    """:func:`mdlp_weighted_splits` as a Python recursion over the nodes (the reference the fused njit search is tested against; the route of the cases it does not take). Cuts in walk order."""
    splits: list[float] = []
    if np.size(x_sorted) == 0:
        return splits
    _, y_compact = np.unique(np.asarray(y_sorted), return_inverse=True)
    cells, counts = class_count_matrix(x_sorted, y_compact.astype(np.int64).ravel())
    _split_weighted_node(
        cells,
        counts,
        0,
        min_split_size=int(min_split_size),
        max_depth=int(max_depth),
        alpha=float(alpha),
        n_permutations=int(n_permutations),
        seed=int(seed),
        bonferroni=bool(bonferroni),
        splits=splits,
    )
    return splits
