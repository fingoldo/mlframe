"""AUD23-61: the split value between two adjacent floats must stay strictly below the upper one, because rows are cut by ``x <= edge``; ``0.5 * (a + b)`` rounds up to ``b`` for some adjacent pairs."""

import numpy as np
import pytest

from mlframe.feature_selection.filters.supervised_binning import _edge_between


def test_the_naive_midpoint_of_adjacent_floats_can_equal_the_upper_value():
    """The premise: for a = 1 + eps and b = 1 + 2 eps the plain midpoint is b."""
    a = np.nextafter(1.0, 2.0)
    b = np.nextafter(a, 2.0)
    assert 0.5 * (a + b) == b


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_edge_separates_the_two_values_for_adjacent_floats(dtype):
    """``lo <= edge < hi``, so ``x <= edge`` keeps ``lo`` left and ``hi`` right."""
    lo = dtype(np.nextafter(dtype(1.0), dtype(2.0)))
    hi = dtype(np.nextafter(lo, dtype(2.0)))
    edge = _edge_between(lo, hi)
    assert lo <= edge < hi


def test_the_edge_is_the_midpoint_when_the_values_are_apart():
    """The usual case is unchanged."""
    assert _edge_between(1.0, 3.0) == 2.0 and _edge_between(-4.0, -2.0) == -3.0
