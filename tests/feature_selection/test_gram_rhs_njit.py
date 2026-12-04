"""The njit Gram pass equals BLAS ``A'A`` / ``A'B`` and ``_ols_solve`` gives the same coefficients on its njit and BLAS routes."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _residual_rescue_fe as R
from mlframe.feature_selection.filters._numba_utils_fe_kernels import gram_rhs_njit


@pytest.mark.parametrize("t", [1, 3])
@pytest.mark.parametrize("n,p", [(500, 4), (10_001, 9), (3, 5)])
def test_gram_equals_blas(n, p, t):
    """Both outputs equal the BLAS products to round-off, including the mirrored lower triangle and a design with fewer rows than chunks."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((n, p))
    B = rng.standard_normal((n, t))
    G, rhs = gram_rhs_njit(A, B, 8)
    np.testing.assert_allclose(G, A.T @ A, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rhs, A.T @ B, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ndim", [1, 2])
def test_ols_solve_njit_route_equals_blas_route(monkeypatch, ndim):
    """``_ols_solve`` returns the same coefficients (and shape) whether the design takes the njit route or the BLAS route."""
    rng = np.random.default_rng(2)
    A = rng.standard_normal((4_000, 6))
    B = A @ rng.standard_normal(6) + 0.1 * rng.standard_normal(4_000)
    if ndim == 2:
        B = np.stack([B, 2.0 * B], axis=1)
    via_njit = R._ols_solve(A, B)
    monkeypatch.setattr(R, "_NJIT_GRAM_MAX_P", 0)
    via_blas = R._ols_solve(A, B)
    assert via_njit.shape == via_blas.shape
    np.testing.assert_allclose(via_njit, via_blas, rtol=1e-9, atol=1e-12)
