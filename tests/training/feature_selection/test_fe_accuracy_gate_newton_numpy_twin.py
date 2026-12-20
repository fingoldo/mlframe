"""The Newton logistic probe under NUMBA_DISABLE_JIT (numpy BLAS form) agrees with the NumPy reference fit on the same seeds."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_accuracy_gate_newton as ng


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_newton_fit_matches_numpy_reference(seed):
    """Test newton fit matches numpy reference."""
    rng = np.random.default_rng(seed)
    n, p = 800, 3
    X = rng.standard_normal((n, p))
    logit = X @ np.array([1.5, -2.0, 0.5]) + 0.3
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(np.float64)
    got = ng.fit_logistic_ridge_newton(X, y, C=1.0)
    ref = ng.fit_logistic_ridge_newton_numpy(X, y, C=1.0)
    assert (got is None) == (ref is None)
    assert got is not None
    np.testing.assert_allclose(got[0], ref[0], rtol=1e-6, atol=1e-8)
    assert got[1] == pytest.approx(ref[1], rel=1e-6, abs=1e-8)
