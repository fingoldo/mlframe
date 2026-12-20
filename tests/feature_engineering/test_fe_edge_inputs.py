"""Edge-input behaviour of the two-step target encoder, variance-gated diffs and windowed edge diffs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_engineering.two_step_target_encode import two_step_recency_weighted_target_encode
from mlframe.feature_engineering.variance_gated_pairwise_diff import variance_gated_pairwise_diff
from mlframe.feature_engineering.windowed_edge_diff import windowed_edge_aggregate_diff


def _events():
    """Tiny event frame with NaN entities."""
    return pd.DataFrame({"e": ["a", "a", "b", None, None, "b"], "f": ["x", "y", "x", "y", "x", "y"], "t": [1.0, 2.0, 1.0, 1.0, 2.0, 3.0]}), np.array(
        [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    )


def test_two_step_rejects_nonpositive_half_life():
    """A zero or negative half-life raises instead of producing inf/NaN weights."""
    df, y = _events()
    for hl in (0.0, -1.0):
        with pytest.raises(ValueError, match="decay_half_life"):
            two_step_recency_weighted_target_encode(df, "e", ["f"], y, "t", hl)


def test_two_step_nan_entity_consistent_between_modes():
    """A NaN entity gets a finite value in both causal and non-causal mode."""
    df, y = _events()
    for causal in (True, False):
        out = two_step_recency_weighted_target_encode(df, "e", ["f"], y, "t", 2.0, causal=causal)
        assert np.isfinite(out[3:5]).all()


def test_two_step_out_of_order_time_does_not_upweight():
    """With an explicit order that runs against time, the carried weights never exceed a plain mean."""
    df = pd.DataFrame({"e": ["a"] * 4, "f": ["x"] * 4, "t": [4.0, 3.0, 2.0, 1.0]})
    y = np.array([1.0, 1.0, 1.0, 1.0])
    out = two_step_recency_weighted_target_encode(df, "e", ["f"], y, "t", 1.0, order=np.arange(4.0))
    assert np.isfinite(out).all()
    assert (out <= 1.0 + 1e-9).all()


def test_variance_gated_single_column_returns_empty_frame():
    """One candidate column yields an empty frame rather than a ValueError."""
    df = pd.DataFrame({"a": np.arange(10.0)})
    out = variance_gated_pairwise_diff(df, ["a"])
    assert out.shape == (10, 0)


def test_windowed_edge_diff_ties_keep_input_order():
    """Tied timestamps keep row order, so first/last edges are deterministic."""
    df = pd.DataFrame({"e": [1, 1, 1, 1], "t": [0, 0, 0, 0], "v": [1.0, 2.0, 3.0, 4.0]})
    out = windowed_edge_aggregate_diff(df, "e", "t", "v", 1, "mean")
    assert out["v_first1_mean"].iloc[0] == 1.0
    assert out["v_last1_mean"].iloc[0] == 4.0
