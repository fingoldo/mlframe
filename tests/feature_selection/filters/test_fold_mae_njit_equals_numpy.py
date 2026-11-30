"""The compiled out-of-fold MAE equals the Gram-total numpy path."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _unary_credit_stats as u


@pytest.mark.parametrize("k", [2, 5, 9])
def test_fold_mae_njit_equals_numpy(k):
    """Same per-fold MAE as ``fold_coefficients`` plus a matrix product, to rounding."""
    rng = np.random.default_rng(k)
    design = np.column_stack([np.ones(3000)] + [rng.normal(size=3000) for _ in range(k - 1)])
    y = design @ rng.normal(size=k) + rng.normal(size=3000)
    ref = np.array([float(np.abs(y[f::5] - design[f::5] @ c).mean()) for f, c in enumerate(u.fold_coefficients(design, y, 5))])
    np.testing.assert_allclose(u.fold_mae(y, design, 5), ref, rtol=1e-9)


def test_squared_errors_njit_equals_numpy():
    """Pointwise out-of-fold squared errors equal the ``fold_coefficients`` computation."""
    rng = np.random.default_rng(3)
    design = np.column_stack([np.ones(2000), rng.normal(size=(2000, 4))])
    y = design @ rng.normal(size=5) + rng.normal(size=2000)
    ref = np.empty(2000)
    for f, c in enumerate(u.fold_coefficients(design, y, 5)):
        ref[f::5] = (y[f::5] - design[f::5] @ c) ** 2
    np.testing.assert_allclose(u._fold_sqerr_nb(design, y, 5, u._GRAM_RIDGE), ref, rtol=1e-8, atol=1e-12)
