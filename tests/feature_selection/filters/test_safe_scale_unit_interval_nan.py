"""``unit_interval`` keeps NaN entries NaN instead of turning the whole column into zeros."""

import numpy as np

from mlframe.feature_selection.filters._safe_scale import unit_interval


def test_single_nan_does_not_zero_the_column():
    """The finite entries are still scaled to [0, 1] and the NaN stays NaN."""
    out = unit_interval(np.array([1.0, np.nan, 3.0, 5.0]))
    assert np.isnan(out[1])
    np.testing.assert_allclose(out[[0, 2, 3]], [0.0, 0.5, 1.0])


def test_all_nan_stays_nan():
    """An all-NaN column propagates NaN."""
    out = unit_interval(np.full(4, np.nan))
    assert out.size == 4
    assert np.isnan(out).all()


def test_constant_column_still_zero():
    """A constant column keeps returning zeros."""
    out = unit_interval(np.full(4, 2.0))
    assert out.size == 4
    assert not out.any()
