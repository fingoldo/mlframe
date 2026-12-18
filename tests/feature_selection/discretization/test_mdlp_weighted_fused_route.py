"""``mdlp_weighted_splits`` answers through one njit call (``mdlp_weighted_cuts_presorted``) and gives the cut points of the Python node recursion.

The edge workers of the fit's categorisation spent most of a column in the recursion's numpy glue (an argsort-based label compaction, a double copy of the column, per-node
reductions) with the GIL held; the fused route has to keep every cut of the recursion, on the label sets and value types the categorisation feeds it.
"""

from __future__ import annotations

import numpy as np
import pytest

import mlframe.feature_selection.filters._mdlp_weighted_groups as mwg
from mlframe.feature_selection.filters._mdlp_weighted_groups import mdlp_weighted_splits, mdlp_weighted_splits_recursive

_KW = {"min_split_size": 25, "max_depth": 6, "alpha": 0.05, "n_permutations": 31, "seed": 3}


def _sorted_case(seed: int, n: int, labels: np.ndarray, tied: bool, dtype) -> "tuple[np.ndarray, np.ndarray]":
    """A column of ``n`` rows (rounded to one decimal when ``tied``) sorted with labels drawn from ``labels`` that depend on it."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    if tied:
        x = np.round(x, 1)
    score = 0.8 * x + rng.standard_normal(n)
    q = np.quantile(score, np.linspace(0, 1, labels.size + 1)[1:-1])
    y = labels[np.searchsorted(q, score)].astype(np.int64)
    order = np.argsort(x, kind="stable")
    return np.ascontiguousarray(x[order].astype(dtype)), np.ascontiguousarray(y[order])


_CASES = [
    (seed, n, labels, tied, dtype)
    for seed, n in ((0, 400), (1, 5000), (2, 40000))
    for labels in (np.array([0, 1]), np.array([0, 1, 2]), np.array([0, 2]), np.array([1, 3, 4, 7, 8]))
    for tied in (False, True)
    for dtype in (np.float64, np.float32)
]


@pytest.mark.parametrize("case", range(len(_CASES)))
def test_fused_route_gives_the_recursion_cuts(case, monkeypatch):
    """Same sorted cut points as the recursion, and the fused kernel did answer (the recursion is not reached)."""
    seed, n, labels, tied, dtype = _CASES[case]
    xs, ys = _sorted_case(seed, n, labels, tied, dtype)
    expected = sorted(mdlp_weighted_splits_recursive(xs, ys, bonferroni=False, **_KW))

    def _no_recursion(*args, **kwargs):
        """Fails the test: the fused route should have answered."""
        raise AssertionError("the recursion ran")

    monkeypatch.setattr(mwg, "mdlp_weighted_splits_recursive", _no_recursion)
    got = sorted(mdlp_weighted_splits(xs, ys, bonferroni=False, **_KW))
    assert got == expected


def test_unsigned_and_narrow_labels_take_the_fused_route():
    """uint8 / int8 labels (the encoded target may be narrow) give the int64 labels' cuts."""
    xs, ys = _sorted_case(4, 6000, np.array([0, 1, 2]), True, np.float32)
    expected = mdlp_weighted_splits(xs, ys, bonferroni=False, **_KW)
    assert expected
    for dt in (np.uint8, np.int8, np.int32):
        assert mdlp_weighted_splits(xs, ys.astype(dt), bonferroni=False, **_KW) == expected


@pytest.mark.parametrize("variant", ["bonferroni", "negative", "wide", "float_labels"])
def test_cases_outside_the_fused_kernel_take_the_recursion(variant, monkeypatch):
    """Bonferroni correction, negative labels, a label range past the cap and float labels go through the recursion, with its result."""
    xs, ys = _sorted_case(5, 3000, np.array([0, 1]), False, np.float64)
    bonferroni = variant == "bonferroni"
    if variant == "negative":
        ys = ys - 1
    elif variant == "wide":
        ys = ys * 1000
    elif variant == "float_labels":
        ys = ys.astype(np.float64)
    expected = mdlp_weighted_splits_recursive(xs, ys, bonferroni=bonferroni, **_KW)
    calls = []
    real = mwg.mdlp_weighted_splits_recursive

    def _spy(*args, **kwargs):
        """Records the call and runs the real recursion."""
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(mwg, "mdlp_weighted_splits_recursive", _spy)
    assert mdlp_weighted_splits(xs, ys, bonferroni=bonferroni, **_KW) == expected
    assert calls == [1]


def test_empty_column_has_no_cut():
    """No rows, no cut."""
    assert mdlp_weighted_splits(np.empty(0), np.empty(0, dtype=np.int64), bonferroni=False, **_KW) == []


@pytest.mark.parametrize("seed", range(6))
def test_table_split_search_is_bit_identical_to_the_computed_logs(seed):
    """``_grouped_best_split_tab_njit`` returns the cell, the gain (same bits) and the candidate count of ``_grouped_best_split_njit``, empty classes and cells included."""
    from mlframe.feature_selection.filters._mdlp_weighted_groups import _group_bounds, _grouped_best_split_njit, _grouped_best_split_tab_njit, log_table

    rng = np.random.default_rng(seed)
    n_cls = (2, 3, 5)[seed % 3]
    counts = rng.integers(0, 4, size=(800 + 300 * seed, n_cls)).astype(np.int64)
    counts[rng.random(counts.shape) < 0.4] = 0
    if seed % 2:
        counts[:, -1] = 0  # a class absent from the node
    lo, hi = _group_bounds(counts)
    for min_split in (1, 25):
        ref = _grouped_best_split_njit(counts, lo, hi, min_split)
        got = _grouped_best_split_tab_njit(counts, lo, hi, min_split, log_table(int(counts.sum())))
        assert got[0] == ref[0] and got[2] == ref[2]
        assert np.float64(got[1]).tobytes() == np.float64(ref[1]).tobytes()


@pytest.mark.parametrize("case", range(0, len(_CASES), 3))
def test_table_tree_walk_gives_the_computed_log_walk_cuts(case):
    """``mdlp_weighted_cuts_presorted_tab`` cuts the column where ``mdlp_weighted_cuts_presorted`` (the honest null's walk) does, on a shared table larger than the column."""
    from mlframe.feature_selection.filters._analytic_mi_null import _min_expected_cell, analytic_null_min_n
    from mlframe.feature_selection.filters._mdlp_weighted_groups import log_table
    from mlframe.feature_selection.filters._numba_utils_mdlp_weighted import mdlp_weighted_cuts_presorted, mdlp_weighted_cuts_presorted_tab

    seed, n, labels, tied, dtype = _CASES[case]
    xs, ys = _sorted_case(seed, n, labels, tied, dtype)
    args = (xs, ys, int(labels.max()) + 1, 25, 6, 0.05, 31, 3, int(analytic_null_min_n()), float(_min_expected_cell()))
    np.testing.assert_array_equal(mdlp_weighted_cuts_presorted_tab(*args, log_table(4 * n)), mdlp_weighted_cuts_presorted(*args))


def test_log_table_grows_and_holds_the_logs():
    """The shared table covers the asked count, keeps growing, and holds ``math.log`` of every index from 1."""
    import math

    from mlframe.feature_selection.filters._mdlp_weighted_groups import log_table

    tab = log_table(1000)
    assert tab.shape[0] > 1000
    assert all(tab[c] == math.log(c) for c in (1, 2, 3, 999, 1000))
    assert log_table(10) is log_table(20)
    assert log_table(tab.shape[0] + 5).shape[0] > tab.shape[0] + 5
