"""The threshold stability report says how many folds back ``heldout_score_mean`` and warns when a fold's held-out scoring fails."""

import logging

import numpy as np

from mlframe.calibration.threshold_optimizer import _threshold_stability_report
from mlframe.utils.log_throttle import reset_throttle_counts


def _data():
    """Separable binary data."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(0.5 * y + rng.random(400) * 0.5, 0, 1)
    return y, p


def test_report_counts_heldout_folds():
    """With a healthy metric all five folds contribute."""
    y, p = _data()
    rep = _threshold_stability_report(y, p, np.linspace(0.05, 0.95, 19), lambda a, b: float((a == b).mean()), 5, 0, 0.15)
    assert rep["n_heldout_folds"] == 5


def test_failing_fold_is_counted_and_warned(caplog):
    """A metric raising on the held-out slice of some folds lowers the count and logs a WARNING."""
    reset_throttle_counts()
    y, p = _data()
    calls = {"n": 0}

    def metric(a, b):
        """Fail on every call after the first few (held-out calls are interleaved with the sweep)."""
        calls["n"] += 1
        if len(a) == 80:
            raise ValueError("boom")
        return float((a == b).mean())

    with caplog.at_level(logging.WARNING):
        rep = _threshold_stability_report(y, p, np.linspace(0.05, 0.95, 19), metric, 5, 0, 0.15)
    assert rep["n_heldout_folds"] == 0
    assert any(r.levelno == logging.WARNING and "held-out scoring failed" in r.getMessage() for r in caplog.records)
