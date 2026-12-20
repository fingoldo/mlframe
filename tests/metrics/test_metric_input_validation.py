"""Input validation of calibration binning labels, ordinal cutpoint init and MASE seasonality."""

import numpy as np
import pytest

from mlframe.metrics.calibration._calibration_plot import calibration_binning
from mlframe.metrics.classification._ordinal_cutpoints import optimal_ordinal_cutpoints
from mlframe.metrics.regression._regression_extras import fast_mase


@pytest.mark.parametrize("strategy", ["uniform", "quantile", "auto"])
def test_calibration_binning_rejects_soft_labels_for_every_strategy(strategy):
    """Fractional labels raise under every strategy instead of being truncated by the uniform branch."""
    rng = np.random.default_rng(0)
    p = rng.random(200)
    soft = np.where(rng.random(200) < 0.5, 0.7, 0.0)
    with pytest.raises(ValueError, match="integer class labels"):
        calibration_binning(soft, p, nbins=10, strategy=strategy)


def test_calibration_binning_accepts_integer_labels_uniform():
    """Integer labels still bin under the uniform strategy."""
    rng = np.random.default_rng(1)
    p = rng.random(200)
    y = (rng.random(200) < p).astype(np.int64)
    _fp, _ft, hits = calibration_binning(y, p, nbins=10, strategy="uniform")
    assert int(hits.sum()) == 200


def test_ordinal_cutpoints_rejects_wrong_length_init():
    """An init whose length is not n_classes - 1 raises ValueError."""
    rng = np.random.default_rng(2)
    y = rng.integers(0, 5, 100)
    p = y + rng.normal(0, 0.3, 100)
    with pytest.raises(ValueError, match="init must have shape"):
        optimal_ordinal_cutpoints(y, p, n_classes=5, init=np.array([0.5, 1.5]))


@pytest.mark.parametrize("seasonality", [0, -1])
def test_fast_mase_rejects_non_positive_seasonality(seasonality):
    """Seasonality below 1 raises instead of reading out of bounds or returning an unexplained NaN."""
    y = np.arange(10, dtype=np.float64)
    with pytest.raises(ValueError, match="seasonality"):
        fast_mase(y, y + 1.0, y, seasonality=seasonality)


def test_fast_mase_valid_seasonality_value():
    """A valid seasonality still returns the scaled error (MAE 1 over naive MAE 1)."""
    y = np.arange(10, dtype=np.float64)
    assert fast_mase(y, y + 1.0, y, seasonality=1) == pytest.approx(1.0)
