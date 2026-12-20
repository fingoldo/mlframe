"""Edge cases of chart helpers: forced-extreme budgeting, single decision-curve warning, F1 sweep NaN and T guards."""

import logging

import numpy as np
import pytest

from mlframe.reporting.charts import _threshold_sweep_kernel as tsk
from mlframe.reporting.charts._sampling import subsample_preserving_extremes
from mlframe.reporting.charts.decision_curve import build_decision_curve_spec


def test_truncated_forced_set_keeps_argmin_argmax_first():
    """With a tiny budget the argmin/argmax points survive, not the lowest sorted indices."""
    x = np.arange(100, dtype=float)
    x[70], x[80] = -50.0, 500.0
    resid = np.zeros(100)
    resid[5:15] = 1.0
    idx = subsample_preserving_extremes(x, sample_size=2, extreme_values=resid, k_extremes=10, rng=0)
    assert sorted(idx.tolist()) == [70, 80]


def test_decision_curve_warns_once(caplog):
    """An off-{0,1} label yields exactly one dropped-rows warning per chart."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200).astype(float)
    y[0] = 2.0
    with caplog.at_level(logging.WARNING):
        build_decision_curve_spec(y, rng.random(200))
    assert sum("dropped" in r.getMessage() for r in caplog.records) == 1


def test_f1_sweep_rejects_single_threshold():
    """T == 1 is invalid for the uniform grid."""
    with pytest.raises(ValueError):
        tsk.f1_sweep_kernel(np.zeros((3, 1), dtype=np.uint8), np.zeros((3, 1)), 1)


def test_f1_sweep_nan_matches_between_paths():
    """NaN probabilities give the same F1 rows in the njit and numpy implementations."""
    rng = np.random.default_rng(1)
    proba = rng.random((200, 2))
    proba[::7, 0] = np.nan
    y = rng.integers(0, 2, (200, 2)).astype(np.uint8)
    ref = tsk._f1_sweep_numpy(y, proba, 11)
    assert np.isfinite(ref).all()
    assert np.array_equal(tsk.f1_sweep_kernel(y, proba, 11), ref)
