"""Cluster 17 regression: the fused-regression bench copy follows the production R2 convention for a constant target (audit 2026-11-20, finding 17-F27)."""

import numpy as np

from mlframe.metrics._benchmarks.bench_fused_regression_metrics import fused_regression_metrics
from mlframe.metrics.core import fast_r2_score


def test_constant_target_r2_matches_production():
    """A constant y_true gives 1.0 for a perfect fit and 0.0 for an imperfect one, like fast_r2_score, never -inf."""
    y = np.full(50, 3.0)
    for pred in (y.copy(), y + 1.0):
        assert fused_regression_metrics(y, pred)["R2"] == fast_r2_score(y, pred)


def test_varying_target_r2_matches_production():
    """Control: on a varying target the bench R2 equals the production R2."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    pred = y + rng.normal(scale=0.3, size=500)
    assert abs(fused_regression_metrics(y, pred)["R2"] - fast_r2_score(y, pred)) < 1e-12
