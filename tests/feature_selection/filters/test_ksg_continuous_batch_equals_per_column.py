"""The ensemble scorer's KSG batch on a continuous target equals the per-column scorer, with and without a column that has missing values."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters._orth_auto_scorer_fe import bound_scorer_dispatch
from mlframe.feature_selection.filters._orthogonal_scorer_auto_fe import _batch_one_scorer


def _batch_and_loop(X: np.ndarray, y: np.ndarray) -> tuple:
    """The batched scores and the per-column scores of the same matrix, with the hyperparameters of the ensemble."""
    dispatch = bound_scorer_dispatch(nbins=10, n_neighbors=3, copula_n_bins=20, dcor_n_sample=500)

    def call(name: str, x: np.ndarray, target: np.ndarray) -> float:
        """The per-column scorer at seed 0, the form ``_batch_one_scorer`` falls back to."""
        return float(dispatch(name, x, target, 0))

    batch = _batch_one_scorer("ksg", X, y, nbins=10, random_state=0, n_neighbors=3, copula_n_bins=20, dcor_n_sample=500, call=call)
    loop = np.array([call("ksg", X[:, j], y) for j in range(X.shape[1])], dtype=np.float64)
    return np.asarray(batch, dtype=np.float64), loop


def test_continuous_batch_equals_per_column():
    """Complete float32 columns against a continuous target: the batch is the per-column loop."""
    rng = np.random.default_rng(0)
    n = 1500
    X = rng.standard_normal((n, 5)).astype(np.float32)
    y = np.sin(2 * X[:, 0]) + 0.3 * rng.standard_normal(n)
    batch, loop = _batch_and_loop(X, y)
    np.testing.assert_allclose(batch, loop, rtol=0, atol=1e-9)
    assert batch[0] > batch[3]


def test_a_column_with_missing_values_keeps_its_own_scorer():
    """The complete columns are batched and the column with NaN is scored alone: the vector still equals the loop."""
    rng = np.random.default_rng(1)
    n = 1200
    X = rng.standard_normal((n, 4)).astype(np.float32)
    X[::7, 2] = np.nan
    y = X[:, 0] ** 2 + 0.2 * rng.standard_normal(n)
    batch, loop = _batch_and_loop(X, y)
    np.testing.assert_allclose(batch, loop, rtol=0, atol=1e-9)
