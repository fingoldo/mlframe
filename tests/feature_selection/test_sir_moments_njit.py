"""The njit SIR moments equal the numpy form of ``_sir_fit`` (mean, covariance, between-slice covariance feed the same eigen-solve)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _sliced_inverse_regression_fe as S
from mlframe.feature_selection.filters._numba_utils_fe_kernels import sir_moments_njit


def _numpy_moments(X: np.ndarray, lab: np.ndarray, H: int) -> tuple:
    """Mean, covariance and between-slice covariance by the host's numpy formulas."""
    n, p = X.shape
    mean = X.mean(axis=0)
    Xc = X - mean
    M = np.zeros((p, p))
    for h in range(H):
        m = lab == h
        d = X[m].mean(axis=0) - mean
        M += (m.sum() / n) * np.outer(d, d)
    return mean, (Xc.T @ Xc) / n, M


@pytest.mark.parametrize("n,p,H", [(500, 3, 4), (20_001, 8, 10), (50, 5, 10)])
def test_moments_equal_numpy(n, p, H):
    """All three outputs agree with numpy to round-off, with H larger than the rows of some slices."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, p)) @ (np.eye(p) + 0.3 * rng.standard_normal((p, p)))
    lab = rng.integers(0, H, n).astype(np.int64)
    present = np.unique(lab)
    lab = np.searchsorted(present, lab).astype(np.int64)
    got = sir_moments_njit(X, lab, int(present.size), 8)
    for g, r in zip(got, _numpy_moments(X, lab, int(present.size))):
        np.testing.assert_allclose(g, r, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("p", [4, 40])
def test_fit_njit_route_equals_numpy_route(monkeypatch, p):
    """``_sir_fit`` returns the same mean and direction whichever route forms the moments."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((3_000, p))
    y = np.tanh(X[:, 0] + 0.5 * X[:, 1]) + 0.2 * rng.standard_normal(3_000)
    monkeypatch.setattr(S, "_NJIT_MAX_COLUMNS", 64)
    a = S._sir_fit(X, y, 10, 1, "t")
    monkeypatch.setattr(S, "_NJIT_MAX_COLUMNS", 0)
    b = S._sir_fit(X, y, 10, 1, "t")
    np.testing.assert_allclose(a[0], b[0], atol=1e-6)
    assert abs(float(a[1][:, 0] @ b[1][:, 0])) / (np.linalg.norm(a[1][:, 0]) * np.linalg.norm(b[1][:, 0])) > 1 - 1e-6
