"""A screen that runs out of time while scoring the candidates does not add the best unconfirmed candidate to the selection."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters import _screen_predictors_steps as steps
from mlframe.feature_selection.filters.screen import screen_predictors


def _two_signals(n: int = 4000, seed: int = 0) -> tuple:
    """Six 4-level factors; the three-class target is the sum of one noisy bit of factor 0 and one of factor 1, the rest is noise."""
    rng = np.random.default_rng(seed)
    factors = rng.integers(0, 4, size=(n, 6)).astype(np.int32)
    flip = rng.random((n, 2)) < 0.1
    bits = ((factors[:, :2] > 1) ^ flip).astype(np.int32)
    targets = (bits[:, 0] + bits[:, 1]).astype(np.int32).reshape(-1, 1)
    return factors, np.full(6, 4, dtype=np.int32), targets, np.array([3], dtype=np.int32)


def _run() -> list:
    """The selected variables of the screen on the two-signal data."""
    fd, fn, td, tn = _two_signals()
    out = screen_predictors(
        factors_data=fd, factors_nbins=fn, factors_names=[f"f{i}" for i in range(6)], targets_data=td, targets_nbins=tn, y=np.array([0], dtype=np.int32),
        full_npermutations=19, baseline_npermutations=5, n_workers=1, verbose=0, random_seed=42,
    )
    return list(out[0])


def test_timeout_does_not_append_the_unconfirmed_candidate(monkeypatch):
    """The first round reports the time as spent: the best expected-gain candidate was never permutation-confirmed, so the selection stays empty (it used to hold that candidate)."""
    assert _run() == [0]

    real = steps.confirm_one_predictor

    def timed_out(*args, **kwargs):
        """The real scoring and confirmation, with the time flag raised."""
        best_candidate, best_gain, confidence, _run_out_of_time, *rest = real(*args, **kwargs)
        return (best_candidate, best_gain, confidence, True, *rest)

    monkeypatch.setattr(steps, "confirm_one_predictor", timed_out)
    assert _run() == []
