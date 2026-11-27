"""The dominant-candidate screen takes its sample from a supplied decision subsample and still finds a dominant column (and none when there is none)."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _fe_dominant_candidate as D


def _frame(n=300_000, k=12, seed=0, dominant=True):
    """float32 noise columns, one of which (when ``dominant``) carries the binary target almost completely."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = pd.DataFrame(rng.standard_normal((n, k)).astype(np.float32), columns=[f"c{j}" for j in range(k)])
    if dominant:
        X["c3"] = (y * 4.0 + rng.standard_normal(n) * 0.2).astype(np.float32)
    return X, y


def test_supplied_sample_finds_the_dominant_column():
    """With a 40000-row random sample index the screen keeps the dominant column and the full-length scoring names it."""
    X, y = _frame()
    idx = np.sort(np.random.default_rng(1).choice(len(y), 40_000, replace=False))
    assert D.dominant_candidate(X, y, sample_idx=idx) == "c3"
    assert D.dominant_candidate(X, y) == "c3"


def test_supplied_sample_finds_nothing_in_noise():
    """No dominant column in pure noise, with or without the supplied sample."""
    X, y = _frame(dominant=False, seed=2)
    idx = np.sort(np.random.default_rng(3).choice(len(y), 40_000, replace=False))
    assert D.dominant_candidate(X, y, sample_idx=idx) is None and D.dominant_candidate(X, y) is None


def test_too_small_a_sample_falls_back_to_the_evenly_spaced_rows():
    """A sample below the minimum is not used: the screen still names the dominant column."""
    X, y = _frame(seed=4)
    assert D.dominant_candidate(X, y, sample_idx=np.arange(1000)) == "c3"
