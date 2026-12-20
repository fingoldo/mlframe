"""The degenerate scan's finite counter equals ``np.isfinite(values).sum()`` for float columns with NaN and +-Inf, strided views included."""

import numpy as np

from mlframe.feature_selection.filters._mrmr_degenerate import _finite_count_njit


def test_finite_count_matches_numpy():
    """float32 / float64, contiguous and strided: the same count numpy gives."""
    rng = np.random.default_rng(0)
    for dt in (np.float32, np.float64):
        m = rng.standard_normal((5000, 3)).astype(dt)
        m[[1, 7, 99], 0] = [np.nan, np.inf, -np.inf]
        for col in (np.ascontiguousarray(m[:, 0]), m[:, 0]):
            assert _finite_count_njit(col) == int(np.isfinite(col).sum()) == 4997
