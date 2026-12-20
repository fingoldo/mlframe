"""The fused bootstrap bundle clips log-loss at the prediction dtype's eps, like the generic fallback."""

import numpy as np
import pytest

from mlframe.evaluation._bootstrap_fused_binary_bundle import _prediction_log_loss_eps, bootstrap_auc_brier_ll_ece_batch
from mlframe.metrics import fast_log_loss


def test_eps_follows_prediction_dtype() -> None:
    """float32 scores use the float32 eps; float64 and integer scores use the float64 eps."""
    assert _prediction_log_loss_eps(np.zeros(3, dtype=np.float32)) == pytest.approx(float(np.finfo(np.float32).eps))
    assert _prediction_log_loss_eps(np.zeros(3, dtype=np.float64)) == pytest.approx(float(np.finfo(np.float64).eps))
    assert _prediction_log_loss_eps(np.zeros(3, dtype=np.int64)) == pytest.approx(float(np.finfo(np.float64).eps))


def test_float32_point_log_loss_matches_fast_log_loss() -> None:
    """With exact 0/1 float32 probabilities the fused point log-loss equals the fallback kernel's value."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.where(rng.random(300) < 0.2, y.astype(np.float32), rng.random(300).astype(np.float32)).astype(np.float32)
    out = bootstrap_auc_brier_ll_ece_batch(y, p, n_bootstrap=20, random_state=0, method="percentile")
    assert out is not None
    assert out["log_loss"]["point"] == pytest.approx(float(fast_log_loss(y.astype(np.float64), p)), rel=1e-6)
