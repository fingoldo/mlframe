"""Hull moving average keeps precision on a series with a huge constant offset."""

import numpy as np

from mlframe.signal.hull_moving_average import _sma


def test_sma_large_offset_matches_exact_rolling_mean():
    """The cumsum SMA of a 1e9-offset series stays within 1e-3 of an exact windowed mean."""
    rng = np.random.default_rng(0)
    x = 1e9 + rng.standard_normal(200_000)
    w = 10
    got = _sma(x, w)
    c = np.cumsum(np.concatenate([[0.0], x - 1e9]))
    exact = 1e9 + (c[w:] - c[:-w]) / w
    assert np.isnan(got[: w - 1]).all()
    assert np.max(np.abs(got[w - 1 :] - exact)) < 1e-3
