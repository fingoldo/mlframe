"""Device Mahalanobis scores match the host ``_score_from_frozen`` at the policy dtype."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._mahalanobis_density_fe import _score_from_frozen
from mlframe.feature_selection.filters._mahalanobis_density_fe_twin_gpu import mahalanobis_scores_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def test_mahalanobis_device_matches_host():
    """Device Mahalanobis scores match the host _score_from_frozen on scaled random data."""
    _needs_gpu()
    rng = np.random.default_rng(7)
    X = rng.standard_normal((5000, 6)) * 4.0 + 10.0
    mu = X.mean(axis=0)
    cov = np.cov(X, rowvar=False)
    sigma_inv = np.linalg.inv(cov)
    host = _score_from_frozen(X, mu, sigma_inv)
    dev = mahalanobis_scores_dev(X, mu, sigma_inv)
    assert dev is not None
    max_err = float(np.max(np.abs(host.astype(np.float64) - dev.astype(np.float64))))
    print(f"max abs error {max_err}")
    assert max_err < 1e-4, f"max abs error {max_err}"
