"""Device biased HSIC per column equals the host ``_hsic_biased_columns_njit`` (median bandwidth, centred y Gram), for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._orthogonal_hsic_fe import _hsic_biased_columns_njit
from mlframe.feature_selection.filters._orthogonal_hsic_fe_twin_gpu import hsic_biased_columns_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _centred_rbf(y: np.ndarray) -> np.ndarray:
    """The centred RBF Gram matrix of ``y`` at its median bandwidth."""
    d = np.abs(y[:, None] - y[None, :])
    s = np.median(d[np.triu_indices(y.size, 1)])
    K = np.exp(-d * d / (2 * s * s))
    H = np.eye(y.size) - np.ones((y.size, y.size)) / y.size
    return H @ K @ H


@pytest.mark.parametrize("seed", [0, 1])
def test_hsic_biased_columns_device_matches_host(seed):
    """``hsic_biased_columns_dev`` matches the host ``_hsic_biased_columns_njit`` column by column within 1e-9."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    m, k = 300, 6
    y = rng.standard_normal(m)
    Lc = _centred_rbf(y)
    X = rng.standard_normal((k, m)) * np.linspace(0.5, 3.0, k)[:, None]
    X[0] = y + 0.1 * rng.standard_normal(m)
    denom = float((m - 1) ** 2)
    out = np.empty(k)
    _hsic_biased_columns_njit(np.ascontiguousarray(X), Lc, denom, out)
    dev = hsic_biased_columns_dev(X, Lc, denom)
    assert dev is not None
    max_err = float(np.max(np.abs(out - dev)))
    print(f"seed {seed} max abs error {max_err}")
    assert max_err < 1e-9
