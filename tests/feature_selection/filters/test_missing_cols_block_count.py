"""auto_detect_missing_cols counts an all-float frame in one block pass and flags exactly the columns the per-column loop flags."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _missingness_fe as M


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_block_count_equals_the_column_loop(dtype, monkeypatch):
    """Same flagged columns, and the block path is the one that answered."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((5000, 60)).astype(dtype)
    for j in range(0, 60, 3):
        a[rng.random(5000) < rng.random() * 0.3, j] = np.nan
    X = pd.DataFrame(a, columns=[f"c{i}" for i in range(60)])
    calls = []
    orig = M._nan_counts_of_float_frame

    def spy(frame):
        """Record the block path."""
        out = orig(frame)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(M, "_nan_counts_of_float_frame", spy)
    got = M.auto_detect_missing_cols(X)
    monkeypatch.setattr(M, "_nan_counts_of_float_frame", lambda frame: None)
    want = M.auto_detect_missing_cols(X)
    assert calls == [True]
    assert got == want and len(got) > 0


def test_mixed_frame_keeps_the_column_loop():
    """A frame with a non-float column is not a single float block: the per-column loop answers."""
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": ["x", None, "y", "z"]})
    assert M._nan_counts_of_float_frame(X) is None
    assert M.auto_detect_missing_cols(X, min_nan_rate=0.1) == ["a", "b"]
