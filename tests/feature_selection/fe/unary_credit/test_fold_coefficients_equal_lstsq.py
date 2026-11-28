"""The Gram-matrix fold fits of the unary-credit pass give the coefficients (and so the out-of-fold errors) of a per-fold ``lstsq``, also on collinear designs where they fall back to the SVD solver."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._unary_credit_stats import OOF_FOLDS, fold_coefficients, fold_mae


def _reference_mae(design: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Out-of-fold MAE with one SVD least-squares fit per fold."""
    fold = np.arange(y.size) % OOF_FOLDS
    out = []
    for k in range(OOF_FOLDS):
        test = fold == k
        coef = np.linalg.lstsq(design[~test], y[~test], rcond=None)[0]
        out.append(float(np.abs(y[test] - design[test] @ coef).mean()))
    return np.asarray(out)


@pytest.mark.parametrize("collinear", [False, True])
@pytest.mark.parametrize("columns", [3, 12, 30])
def test_fold_mae_equals_the_per_fold_svd_fit(columns, collinear):
    """Same out-of-fold MAE as the SVD fits, with an exact linear dependency among the columns or without."""
    rng = np.random.default_rng(columns)
    n = 4000
    design = np.column_stack([np.ones(n), rng.standard_normal((n, columns - 1))])
    if collinear and columns > 3:
        design[:, 3] = design[:, 1] + 2.0 * design[:, 2]
    y = design[:, :3] @ np.array([1.0, 2.0, -1.0]) + 0.3 * rng.standard_normal(n)
    np.testing.assert_allclose(fold_mae(y, design), _reference_mae(design, y), rtol=1e-6, atol=1e-9)


def test_one_coefficient_vector_per_fold():
    """``folds`` vectors of the design's width."""
    rng = np.random.default_rng(0)
    design = np.column_stack([np.ones(500), rng.standard_normal((500, 4))])
    coefs = fold_coefficients(design, rng.standard_normal(500))
    assert len(coefs) == OOF_FOLDS and all(c.shape == (5,) for c in coefs)
