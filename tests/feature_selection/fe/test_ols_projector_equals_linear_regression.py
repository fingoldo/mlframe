"""The cached SVD-projector residual of the pure-form non-separability gate equals the ``LinearRegression`` residual it replaced, with a rank-deficient basis too."""

import numpy as np
import pytest

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from mlframe.feature_selection.filters import _fe_pure_form_retention as fpr


@pytest.mark.parametrize("deficient", [False, True])
def test_projector_residual_equals_linear_regression(deficient):
    """Several targets against one basis: the residuals agree to 1e-9 with the least-squares fit of the same rank cut, and two exact linear dependencies are cut on any
    LAPACK build (``eps * s_max``, the cut of ``LinearRegression``, kept one of them on the CI runners: rank 8 instead of 7). A full-rank basis gives the
    ``LinearRegression`` residual itself."""
    rng = np.random.default_rng(0)
    n = 800
    X = rng.standard_normal((n, 9))
    if deficient:
        X[:, 4] = X[:, 1] * 2.0
        X[:, 7] = X[:, 0] - X[:, 2]
    Xs = StandardScaler().fit_transform(X)
    basis = fpr._ols_projector_basis(Xs)
    Xc = Xs - Xs.mean(axis=0)
    assert basis.shape[1] == (7 if deficient else 9) == np.linalg.matrix_rank(Xc)
    for seed in range(5):
        y = np.random.default_rng(seed).standard_normal(n) + 0.3 * X[:, 0] ** 2
        yc = y - y.mean()
        got = yc - basis @ (basis.T @ yc)
        coef, *_ = np.linalg.lstsq(Xc, yc, rcond=None)  # the same rank cut
        np.testing.assert_allclose(got, yc - Xc @ coef, atol=1e-9, rtol=1e-9)
        if not deficient:
            want = y - LinearRegression().fit(Xs, y).predict(Xs)
            np.testing.assert_allclose(got, want, atol=1e-9, rtol=1e-9)
