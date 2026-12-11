"""The gate's fused cut kernel returns the draw's rows and the non-finite count the numpy expressions give, NaN and +-Inf included."""

import numpy as np

from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._engineered_gates import _draw_rows_and_nonfinite_njit


def test_rows_and_nonfinite_count_match_numpy():
    """float32 and float64 columns with NaN, +Inf and -Inf entries: identical rows, identical count."""
    rng = np.random.default_rng(0)
    for dt in (np.float32, np.float64):
        a = rng.standard_normal(10000).astype(dt)
        a[[3, 50, 900]] = [np.nan, np.inf, -np.inf]
        draw = rng.choice(a.size, 700, replace=False)
        rows, bad = _draw_rows_and_nonfinite_njit(a, draw)
        np.testing.assert_array_equal(rows, a[draw])
        assert rows.dtype == a.dtype
        assert bad == a.size - np.count_nonzero(np.isfinite(a)) == 3
