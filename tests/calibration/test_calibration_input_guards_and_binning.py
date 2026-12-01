"""Input guards of the calibration helpers: group constraints, plotting side effects, non-finite binning, label semantics, ensembling args."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from mlframe.calibration.confidence_shrinkage import compute_oof_confidence
from mlframe.calibration.ensembling import odds_ratio_combine
from mlframe.calibration.group_zero_sum_constraint import apply_group_zero_sum_constraint_multi
from mlframe.calibration.quality import estimate_calibration_quality_binned, make_custom_calibration_plot, mutual_information_score


def test_multi_constraint_rejects_short_target_sums() -> None:
    """A target_sums shorter than groups raises instead of silently dropping the trailing constraints."""
    preds = np.arange(6, dtype=float)
    g1 = np.array([0, 0, 0, 1, 1, 1])
    g2 = np.array([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="target_sums"):
        apply_group_zero_sum_constraint_multi(preds, [g1, g2], target_sums=[0.0])


def test_skip_plotting_does_not_close_callers_figure() -> None:
    """skip_plotting=True must leave an unrelated open pyplot figure alone."""
    plt.close("all")
    fig = plt.figure()
    rng = np.random.default_rng(0)
    p = rng.random(200)
    y = (rng.random(200) < p).astype(int)
    make_custom_calibration_plot(y, np.column_stack([1 - p, p]), 2, skip_plotting=True)
    assert plt.get_fignums() == [fig.number]
    plt.close("all")


def test_binning_ignores_nan_predictions() -> None:
    """Rows with a NaN prediction are dropped, so the top pocket reflects only scored rows."""
    rng = np.random.default_rng(1)
    n = 1000
    p = rng.random(n)
    y = (rng.random(n) < p).astype(np.float64)
    p_nan = p.copy()
    nan_rows = rng.choice(n, 100, replace=False)
    p_nan[nan_rows] = np.nan
    y[nan_rows] = 1.0
    _, _, data, _ = estimate_calibration_quality_binned(y, p_nan, nbins=10)
    assert data[:, 2].sum() == n - 100
    keep = ~np.isnan(p_nan)
    _, _, ref, _ = estimate_calibration_quality_binned(y[keep], p_nan[keep], nbins=10)
    np.testing.assert_allclose(data, ref)


def test_mutual_information_accepts_series() -> None:
    """A pandas Series target works (it has no .reshape)."""
    rng = np.random.default_rng(2)
    y = rng.random(300)
    preds = y + 0.1 * rng.random(300)
    got = mutual_information_score(pd.Series(y), preds)
    assert got == pytest.approx(mutual_information_score(y, preds))


def test_oof_confidence_positive_means_label_one() -> None:
    """Labels {1, 2} are read as 'label == 1' positives, not summed as counts."""
    pred = np.array([0.9, 0.8, 0.2, 0.1])
    as_binary = compute_oof_confidence(pred, np.array([1, 1, 0, 0]))
    shifted = compute_oof_confidence(pred, np.array([1, 1, 2, 2]))
    assert shifted == pytest.approx(as_binary)


def test_odds_ratio_combine_validates_arguments() -> None:
    """A misspelt on_correlation_violation and a mis-shaped weights fail fast on every path."""
    p = np.full((10, 3), 0.6)
    with pytest.raises(ValueError, match="on_correlation_violation"):
        odds_ratio_combine(p, check_independence=True, on_correlation_violation="not_a_policy")
    with pytest.raises(ValueError, match="weights shape"):
        odds_ratio_combine(p, weights=np.ones(2), check_independence=True, on_correlation_violation="fallback")
