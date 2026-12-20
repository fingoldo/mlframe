"""Weighted-count MDLP: tied x keep their class proportions, and the weighted scan equals the scan of the expanded (repeated-row) data."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _mdlp_weighted_groups as W
from mlframe.feature_selection.filters._mdlp_validated_split import _permutation_null_gain_njit
from mlframe.feature_selection.filters._numba_utils_cross_module import _count_candidates_njit
from mlframe.feature_selection.filters._numba_utils_split_edge import _edge_between
from mlframe.feature_selection.filters.supervised_binning import _mdlp_best_split_njit, mdlp_bin_edges


def _expanded_sorted(x_cells: np.ndarray, weights: np.ndarray, y_pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Repeat each (x, y) pair by its weight and sort by (x, y): the expanded data the weighted scan must equal."""
    x_rep = np.repeat(x_cells, weights)
    y_rep = np.repeat(y_pairs, weights)
    order = np.lexsort((y_rep, x_rep))
    return x_rep[order], y_rep[order]


@pytest.mark.parametrize("seed", range(6))
def test_weighted_counts_equal_expanded_counts_and_scan(seed):
    """Per-cell class counts from pair weights equal the expanded data's counts; the weighted best split equals the production kernel on the expanded rows."""
    rng = np.random.default_rng(seed)
    n_cells, n_cls = int(rng.integers(3, 6)), int(rng.integers(2, 4))
    pairs = [(c, k) for c in range(n_cells) for k in range(n_cls)]
    x_cells = np.array([p[0] for p in pairs], dtype=np.float64)
    y_pairs = np.array([p[1] for p in pairs], dtype=np.int64)
    weights = rng.integers(1, 40, size=len(pairs))
    x_sorted, y_sorted = _expanded_sorted(x_cells, weights, y_pairs)
    min_split = int(rng.integers(2, 10))

    cells, counts = W.class_count_matrix(x_sorted, y_sorted)
    assert np.array_equal(cells, np.arange(n_cells, dtype=np.float64))
    expected = np.zeros((n_cells, n_cls), dtype=np.int64)
    np.add.at(expected, (x_cells.astype(np.int64), y_pairs), weights)
    assert np.array_equal(counts, expected)

    lo, hi = W._group_bounds(counts)
    best_cell, gain, n_cand = W._grouped_best_split_njit(counts, lo, hi, min_split)
    best_idx, best_gain, _h, _nl, _nr = _mdlp_best_split_njit(x_sorted, y_sorted, n_cls, min_split)
    assert best_gain == pytest.approx(gain, abs=1e-9)
    assert n_cand == _count_candidates_njit(x_sorted, y_sorted, min_split)
    if best_idx < 0:
        assert best_cell < 0
    else:
        assert best_cell >= 0
        assert _edge_between(x_sorted[best_idx], x_sorted[best_idx + 1]) == _edge_between(cells[best_cell], cells[best_cell + 1])


def _expanded_null_oracle(labels, offsets, n_cells, n_cls, min_split, n_perm, seed):
    """Reference null for the cell-preserving shuffle: permute the labels of the expanded vector (each row keeps its cell), rebuild the weighted counts and take the best split gain, once per permutation."""
    rng = np.random.default_rng(seed)
    cell_of_row = np.repeat(np.arange(n_cells), np.diff(offsets))
    out = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        lab = labels.copy()
        rng.shuffle(lab)  # every row keeps its cell; the labels are permuted over the whole expanded vector
        counts = np.zeros((n_cells, n_cls), dtype=np.float64)
        np.add.at(counts, (cell_of_row, lab), 1.0)
        lo_arr, hi_arr = W._group_bounds(counts)
        _best_cell, gain, _n_cand = W._grouped_best_split_njit(counts, lo_arr, hi_arr, min_split)
        out[p] = gain
    return out


@pytest.mark.parametrize("seed", range(4))
def test_expanded_null_matches_production_null_statistically(seed):
    """The cell-preserving label shuffle yields the same null-gain distribution as the production shuffle on the expanded rows."""
    rng = np.random.default_rng(100 + seed)
    x_sorted = np.sort(rng.integers(0, 12, size=400).astype(np.float64))
    y_sorted = rng.integers(0, 3, size=400).astype(np.int64)
    _, counts = W.class_count_matrix(x_sorted, y_sorted)
    n_cells, n_cls = counts.shape
    labels = np.repeat(np.tile(np.arange(n_cls, dtype=np.int64), n_cells), counts.ravel())
    offsets = np.zeros(n_cells + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts.sum(axis=1))
    new_null = _expanded_null_oracle(labels, offsets, n_cells, n_cls, 5, 400, 7 + seed)
    ref_null = _permutation_null_gain_njit(x_sorted, y_sorted, n_cls, 5, 400, 7 + seed)
    assert new_null.shape == ref_null.shape == (400,)
    # Both are null samples of the same statistic: means agree within a generous multiple of the standard error.
    se = np.sqrt(new_null.var() / 400 + ref_null.var() / 400) + 1e-9
    assert abs(new_null.mean() - ref_null.mean()) < 6.0 * se + 1e-3


def test_integer_column_with_signal_gets_a_cut():
    """x in 0..9 with y ~ Bernoulli(x/9): the default path returns at least one interior cut (the old duplicate collapse gave none on tied values)."""
    rng = np.random.default_rng(0)
    x = rng.integers(0, 10, 2000).astype(np.float64)
    y = (rng.random(2000) < x / 9).astype(np.int64)
    edges = mdlp_bin_edges(x, y)
    assert edges.size > 2
    assert np.all(np.diff(edges[1:-1]) > 0)


def test_tied_continuous_column_with_signal_gets_cuts():
    """200 distinct tied values (above the old 64-value threshold) carry signal: the weighted default path must still cut."""
    rng = np.random.default_rng(1)
    x = np.round(rng.random(3000) * 199)
    y = (rng.random(3000) < x / 199).astype(np.int64)
    assert mdlp_bin_edges(x, y).size > 2


def test_fast_mode_defined_on_tied_and_integer_inputs():
    """fast_mode (classic Fayyad-Irani, raw rows, no weighting) still cuts both tied inputs and is deterministic."""
    rng = np.random.default_rng(0)
    x = rng.integers(0, 10, 2000).astype(np.float64)
    y = (rng.random(2000) < x / 9).astype(np.int64)
    e1 = mdlp_bin_edges(x, y, fast_mode=True)
    e2 = mdlp_bin_edges(x, y, fast_mode=True)
    assert e1.size > 2
    assert np.array_equal(e1, e2)
    x2 = np.round(rng.random(3000) * 199)
    y2 = (rng.random(3000) < x2 / 199).astype(np.int64)
    assert mdlp_bin_edges(x2, y2, fast_mode=True).size > 2
