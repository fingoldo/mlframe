"""Tied values share one rank position in the sufficiency test's rank transform."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_sufficiency import _rank01


def test_tied_values_get_one_position():
    """Rows with the same value map to the same ``u``, not to a row-order spread."""
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 4, 400).astype(np.float64)
    u = _rank01(codes)
    for level in range(4):
        group = u[codes == level]
        assert group.size > 0
        assert np.ptp(group) == 0.0


def test_distinct_values_keep_midpoint_ranks():
    """Without ties the positions are the usual (rank + 0.5) / n."""
    u = _rank01(np.array([3.0, 1.0, 2.0]))
    np.testing.assert_allclose(u, np.array([2.5, 0.5, 1.5]) / 3.0, rtol=1e-6)
