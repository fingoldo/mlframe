"""Lag ring buffer sized per entity matches a naive reference; the hybrid MI gate bins a continuous target through the shared encoder."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._temporal_agg_fe import _lag_ring_buffer_njit, hybrid_temporal_agg_fe


def test_lag_ring_matches_naive_reference():
    """Entities with fewer rows than max_lag and one long entity give the naive per-entity list answer."""
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 6, size=300).astype(np.int64)
    codes[:150] = 0
    vals = rng.normal(size=300)
    lags = np.array([1, 3, 30], dtype=np.int64)
    got = _lag_ring_buffer_njit(vals, codes, lags, 6)
    hist = {g: [] for g in range(6)}
    exp = np.full((3, 300), np.nan)
    for i in range(300):
        h = hist[int(codes[i])]
        for k, lag in enumerate(lags):
            if len(h) >= lag:
                exp[k, i] = h[-lag]
        h.append(vals[i])
    assert np.isfinite(exp).any()
    np.testing.assert_array_equal(got, exp)


def test_hybrid_runs_with_continuous_target():
    """A continuous float target goes through the shared encoder and yields a scores frame with finite MI."""
    rng = np.random.default_rng(2)
    n = 400
    X = pd.DataFrame({"e": rng.integers(0, 20, n), "t": np.arange(n), "v": rng.normal(size=n)})
    y = rng.normal(size=n)
    _, _, _, scores = hybrid_temporal_agg_fe(X, y, entity_cols=["e"], value_cols=["v"], time_col="t")
    assert len(scores) > 0
    assert np.isfinite(scores["mi"].to_numpy()).all()
