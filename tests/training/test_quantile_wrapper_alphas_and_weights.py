"""``_QuantileMultiOutputWrapper``: alphas must be sorted, and a TypeError from a weighted fit is not mistaken for "no sample_weight support"."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from mlframe.training.quantile_wrapper import _QuantileMultiOutputWrapper


class _Base(RegressorMixin, BaseEstimator):
    """Constant-quantile regressor; its fit accepts ``sample_weight`` and raises TypeError on a 2-D weight."""

    def __init__(self, alpha: float = 0.5):
        """Store the quantile level."""
        self.alpha = alpha

    def fit(self, X, y, sample_weight=None):
        """Fit the alpha-quantile of ``y``."""
        if sample_weight is not None and np.ndim(sample_weight) != 1:
            raise TypeError("sample_weight must be 1-D")
        self.q_ = float(np.quantile(y, self.alpha))
        return self

    def predict(self, X):
        """Constant prediction."""
        return np.full(len(X), self.q_)


class _NoWeight(_Base):
    """Same estimator but ``fit`` has no ``sample_weight`` parameter."""

    def fit(self, X, y):
        """Fit the alpha-quantile of ``y``."""
        self.q_ = float(np.quantile(y, self.alpha))
        return self


def _xy():
    """Tiny 1-D problem."""
    y = np.arange(50, dtype=float)
    return y.reshape(-1, 1), y


def test_unsorted_alphas_raise():
    """Unsorted alphas would scramble the column-to-alpha mapping after the sort-crossing fix."""
    X, y = _xy()
    with pytest.raises(ValueError, match="sorted ascending"):
        _QuantileMultiOutputWrapper(_Base(), alphas=(0.9, 0.1, 0.5), n_jobs=1).fit(X, y)


def test_type_error_inside_weighted_fit_propagates():
    """A genuine TypeError raised by a weight-aware fit is not swallowed into an unweighted refit."""
    X, y = _xy()
    with pytest.raises(TypeError, match="1-D"):
        _QuantileMultiOutputWrapper(_Base(), alphas=(0.1, 0.9), n_jobs=1).fit(X, y, sample_weight=np.ones((50, 2)))


def test_estimator_without_sample_weight_fits_unweighted():
    """An estimator whose fit has no ``sample_weight`` parameter is fitted unweighted."""
    X, y = _xy()
    w = _QuantileMultiOutputWrapper(_NoWeight(), alphas=(0.1, 0.9), n_jobs=1).fit(X, y, sample_weight=np.ones(50))
    pred = w.predict(X)
    assert pred.shape == (50, 2)
    assert pred[0, 0] < pred[0, 1]
