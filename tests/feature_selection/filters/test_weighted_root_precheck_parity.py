"""The root verdicts of the honest null's shortcuts are the root verdict of the production weighted-cell MDLP search.

The packed root precheck (``dedup_label_bits`` + ``root_decision_packed``, its unpacked twin ``root_decision_binary``) and the host decision of the device route's tied columns
(``weighted_root_accepts``) skip the full tree search on a permuted target. Each must accept the root exactly when ``mdlp_weighted_splits`` puts a first cut, on tied and tie-free columns.
"""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._analytic_mi_null import _min_expected_cell, analytic_null_min_n
from mlframe.feature_selection.filters._mdlp_weighted_groups import mdlp_weighted_splits_recursive as mdlp_weighted_splits
from mlframe.feature_selection.filters._numba_utils_mdlp_weighted import weighted_root_accepts
from mlframe.feature_selection.filters._numba_utils_root_decision import (
    ACCEPTED,
    UNDECIDED,
    _dedup_binary_stream,
    column_tie_runs,
    dedup_label_bits,
    pack_sorted_labels,
    root_decision_binary,
    root_decision_packed,
)

_MIN_SPLIT = 5
_ALPHA = 0.05


def _case(seed: int, n_classes: int = 2):
    """A column of 30000 rows (tied to one decimal on even seeds, tie-free on odd ones) and labels with a weak, a strong or no dependence on it."""
    rng = np.random.default_rng(seed)
    n = 30000
    x = rng.standard_normal(n)
    if seed % 2 == 0:
        x = np.round(x, 1)
    strength = (0.0, 0.03, 0.5)[seed % 3]
    y = np.clip(np.floor((strength * x + rng.standard_normal(n)) * 0.7 + n_classes / 2.0), 0, n_classes - 1).astype(np.int64)
    if n_classes == 2:
        y = (strength * x + rng.standard_normal(n) > 0).astype(np.int64)
    return x, y


def _weighted_root_accepted(x: np.ndarray, y: np.ndarray) -> bool:
    """Whether the production weighted-cell search (depth one: the root only) accepts a cut."""
    order = np.argsort(x, kind="stable")
    return len(mdlp_weighted_splits(x[order], y[order], min_split_size=_MIN_SPLIT, max_depth=1, alpha=_ALPHA, n_permutations=15, seed=0, bonferroni=False)) > 0


@pytest.mark.parametrize("seed", list(range(12)))
def test_packed_precheck_verdict_is_the_weighted_root_verdict(seed):
    """The packed and the unpacked precheck give the weighted search's root verdict, including on tied columns where the old deduplicated stream did not."""
    x, y = _case(seed)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    run_start, run_end = column_tie_runs(xs)
    n = xs.shape[0]
    raw_bits = np.empty((n + 63) >> 6, dtype=np.uint64)
    pack_sorted_labels(y.astype(np.int8), order.astype(np.int64), raw_bits)
    dd = np.empty(((n + 63) >> 6) + 1, dtype=np.uint64)
    forb = np.empty(run_start.shape[0] + 1, dtype=np.int64)
    m, nf = dedup_label_bits(raw_bits, n, run_start, run_end, dd, forb)
    assert m == n
    min_n, min_cell = int(analytic_null_min_n()), float(_min_expected_cell())
    packed = root_decision_packed(dd, m, forb, nf, _MIN_SPLIT, _ALPHA, min_n, min_cell)
    yd = np.empty(n, dtype=np.int8)
    unpacked = root_decision_binary(y[order].astype(np.int8), run_start, run_end, yd, np.empty(run_start.shape[0] + 1, dtype=np.int64), _MIN_SPLIT, _ALPHA, min_n, min_cell)
    assert packed != UNDECIDED
    assert packed == unpacked
    assert (packed == ACCEPTED) == _weighted_root_accepted(x, y)


def test_weighted_stream_keeps_every_row_of_a_tie_run():
    """A run of tied values emits all its zeros, then all its ones; the only forbidden boundary is the 0 to 1 change inside the run."""
    ys = np.array([1, 0, 1, 0, 0, 1], dtype=np.int8)
    run_start = np.array([1], dtype=np.int64)
    run_end = np.array([5], dtype=np.int64)
    yd = np.empty(6, dtype=np.int8)
    forb = np.empty(2, dtype=np.int64)
    m, nf = _dedup_binary_stream(ys, run_start, run_end, yd, forb)
    assert m == 6 and nf == 1
    assert yd.tolist() == [1, 0, 0, 0, 1, 1]
    assert forb[0] == 3


@pytest.mark.parametrize("n_classes", [2, 3])
def test_host_tied_root_verdicts_are_the_weighted_root_verdicts(n_classes):
    """``weighted_root_accepts`` (the device route's tied columns) gives the weighted search's root verdict on every permutation of tied and tie-free columns."""
    rng = np.random.default_rng(7)
    cols = [_case(seed, n_classes) for seed in range(6)]
    x_all = np.stack([c[0] for c in cols], axis=1)
    y = cols[2][1]
    order = np.stack([np.argsort(x_all[:, j], kind="stable") for j in range(x_all.shape[1])]).astype(np.int64)
    tie = np.zeros(order.shape, dtype=np.uint8)
    for j in range(order.shape[0]):
        xs = x_all[order[j], j]
        tie[j, :-1] = xs[1:] == xs[:-1]
    y_perm = np.stack([y] + [rng.permutation(y) for _ in range(5)])
    slots = np.arange(order.shape[0], dtype=np.int64)
    got = weighted_root_accepts(order, tie, y_perm, slots, n_classes, _MIN_SPLIT, _ALPHA, int(analytic_null_min_n()), float(_min_expected_cell()))
    assert y_perm.shape[0] == 6 and order.shape[0] == 6, "six permutations of six columns must be compared"
    assert got.shape == (6, 6)
    pairs = [(b, j) for b in range(y_perm.shape[0]) for j in range(order.shape[0])]
    assert len(pairs) == 36
    for b, j in pairs:
        assert bool(got[b, j]) == _weighted_root_accepted(x_all[:, j], y_perm[b]), (b, j)
    assert got.any() and not got.all()
