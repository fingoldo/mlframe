"""Parity of the GPU twins of the file set A against their host functions, on small seeded inputs."""

from __future__ import annotations

import numpy as np
import pytest

from ._gpu_support import require_device


@pytest.mark.parametrize("real", ["double", "float"])
def test_abs_corr_twin_matches_host(real):
    """Device held-out absolute correlation matches the host proposer with NaN and inf rows, and is 0.0 for a constant feature."""
    require_device()
    from mlframe.feature_selection.filters._fe_auto_escalation_proposers import _heldout_abs_corr
    from mlframe.feature_selection.filters._fe_auto_escalation_proposers_twin_gpu import heldout_abs_corr_dev

    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    x = y * 0.7 + rng.normal(size=500)
    x[3] = np.nan
    x[7] = np.inf
    host = _heldout_abs_corr(x, y)
    dev = heldout_abs_corr_dev(x, y, real=real)
    assert dev == pytest.approx(host, rel=1e-4 if real == "float" else 1e-9, abs=1e-6)
    assert heldout_abs_corr_dev(np.ones(50), rng.normal(size=50), real=real) == 0.0


@pytest.mark.parametrize("real", ["double", "float"])
def test_oof_squared_error_twin_matches_host(real):
    """Device out-of-fold squared error matches the host ``oof_squared_error`` in double and float precision."""
    require_device()
    from mlframe.feature_selection.filters._fe_credit_parsimony import FOLDS, RIDGE, _standardise, oof_squared_error
    from mlframe.feature_selection.filters._fe_credit_parsimony_twin_gpu import oof_squared_error_dev

    rng = np.random.default_rng(1)
    n = 400
    design = _standardise(rng.normal(size=(n, 4)))
    y = design[:, 0] * 0.5 + rng.normal(size=n)
    folds = rng.permutation(n) % FOLDS
    host = oof_squared_error(design, y, folds)
    dev = oof_squared_error_dev(design, y, folds, RIDGE, FOLDS, real=real).get()
    tol = 1e-3 if real == "float" else 1e-8
    np.testing.assert_allclose(dev, host, rtol=tol, atol=tol)


@pytest.mark.parametrize("real", ["double", "float"])
def test_ridge_closed_form_twin_matches_host(real):
    """Device closed-form ridge fit matches the host coefficients and intercept in double and float precision."""
    require_device()
    import cupy as cp

    from mlframe.feature_selection.filters._fe_probe_ridge import fit_ridge_closed_form
    from mlframe.feature_selection.filters._fe_probe_ridge_twin_gpu import fit_ridge_closed_form_dev

    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 5))
    y = X @ np.arange(1.0, 6.0) + 0.3 + rng.normal(size=300)
    host = fit_ridge_closed_form(X, y, alpha=1.0)
    dev = fit_ridge_closed_form_dev(X, y, alpha=1.0, real=real)
    assert host is not None and dev is not None
    tol = 1e-3 if real == "float" else 1e-8
    np.testing.assert_allclose(cp.asnumpy(dev[0]), host[0], rtol=tol, atol=tol)
    assert dev[1] == pytest.approx(host[1], rel=tol, abs=tol)
