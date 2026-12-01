"""Yeo-Johnson forward keeps NaN rows NaN on the numba path (n >= 10k) just like the numpy path."""

from __future__ import annotations

import numpy as np

from mlframe.training.composite.transforms.unary import _YJ_NUMBA_MIN_N, _yj_forward


def test_nan_rows_stay_nan_on_large_input():
    """Non-finite y rows map to NaN and finite rows match the numpy twin."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=_YJ_NUMBA_MIN_N + 5)
    nan_rows = np.arange(0, y.size, 97)
    y[nan_rows] = np.nan
    out = _yj_forward(y, 0.7)
    assert np.isnan(out[nan_rows]).all()
    small = _yj_forward(y[:50], 0.7)
    assert np.allclose(out[:50], small, equal_nan=True)
