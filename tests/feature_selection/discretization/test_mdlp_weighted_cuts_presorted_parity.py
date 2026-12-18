"""The honest null's njit cut search re-bins a permuted target exactly as the production default binning does.

The default MDLP binning keeps duplicate (x, y) pairs as cell weights (``mdlp_weighted_splits``); the njit kernels of the honest null had kept the older row-deduplicated
search with a different permutation null, so on tied columns (and on permutation-tested nodes) the batched null binned differently from the per-permutation route.
"""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._analytic_mi_null import _min_expected_cell, analytic_null_min_n
from mlframe.feature_selection.filters._mdlp_weighted_groups import mdlp_weighted_splits_recursive as mdlp_weighted_splits
from mlframe.feature_selection.filters._numba_utils import _mdlp_cuts_presorted


def _columns():
    """Tie-free and tied binary-target columns at sizes that exercise the permutation-tested and the analytic nodes, with and without signal."""
    rng = np.random.default_rng(5)
    for n in (60, 240, 3000):
        x_cont = rng.standard_normal(n)
        x_tied = np.round(rng.standard_normal(n) * 2.0)  # a few dozen tied values
        for x in (x_cont, x_tied):
            for signal in (0.0, 1.0):
                y = ((signal * x + rng.standard_normal(n)) > 0).astype(np.int64)
                yield x, y
                yield x, rng.permutation(y)


@pytest.mark.parametrize("case", list(range(24)))
def test_njit_cuts_match_weighted_production_binning(case):
    """The presorted njit cut search returns exactly the cut points of ``mdlp_weighted_splits`` on the same sorted column."""
    x, y = list(_columns())[case]
    order = np.argsort(x, kind="stable")
    xs = np.ascontiguousarray(x[order])
    ys = np.ascontiguousarray(y[order])
    expected = np.sort(np.asarray(mdlp_weighted_splits(xs, ys, min_split_size=5, max_depth=4, alpha=0.05, n_permutations=15, seed=0, bonferroni=False)))
    got = _mdlp_cuts_presorted(xs, ys, 2, 5, 4, 0.05, 15, 0, int(analytic_null_min_n()), float(_min_expected_cell()))
    np.testing.assert_array_equal(got, expected)
