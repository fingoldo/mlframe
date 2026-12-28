"""An optional argument is passed when the signature takes it. A ``TypeError`` raised inside the call reaches the caller; it is not a reason to call again with less."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin

from mlframe.training.composite.ensemble import _transform_pair_via
from mlframe.training.reporting._reporting_probabilistic_helpers import _report_probabilist_each_column_bit_identical

_X = np.arange(12, dtype=np.float64).reshape(6, 2)
_Y = np.array([0, 1, 0, 1, 0, 1])


class _Centering(BaseEstimator, TransformerMixin):
    """Subtracts the train mean; its ``fit`` takes no target."""

    def fit(self, X):
        """Remember the mean."""
        self.mean_ = X.mean(axis=0)
        return self

    def transform(self, X):
        """Centre X."""
        return X - self.mean_


class _BrokenOnTarget(_Centering):
    """Takes a target and fails on it with a ``TypeError`` of its own."""

    def fit(self, X, y=None):
        """Fail when a target is given."""
        if y is not None:
            raise TypeError("unsupported target dtype")
        return super().fit(X)


def test_a_pipeline_whose_fit_takes_no_target_is_fit_on_x_alone():
    """``fit(X)`` pipelines still work."""
    train, holdout = _transform_pair_via(_Centering(), _X[:4], _X[4:], y_train=_Y[:4])
    np.testing.assert_allclose(train.mean(axis=0), 0.0)
    np.testing.assert_allclose(holdout, _X[4:] - _X[:4].mean(axis=0))


def test_a_type_error_of_the_fit_itself_is_not_hidden_by_a_fit_without_the_target():
    """The pipeline used to be refit without ``y`` here, and the component was scored on the wrong fit."""
    with pytest.raises(TypeError, match="unsupported target dtype"):
        _transform_pair_via(_BrokenOnTarget(), _X[:4], _X[4:], y_train=_Y[:4])


def test_the_per_class_ice_is_asked_for_only_where_the_metric_knows_it():
    """A metric without ``return_per_class`` gives the plain value; one with it gives both."""
    assert _report_probabilist_each_column_bit_identical(lambda y_true, y_score: 0.25, _Y, _X, None, None) == (None, 0.25)
    with_classes = lambda y_true, y_score, return_per_class=False: (0.5, {0: 0.5}) if return_per_class else 0.5
    assert _report_probabilist_each_column_bit_identical(with_classes, _Y, _X, None, None) == ({0: 0.5}, 0.5)


def test_a_type_error_inside_the_ice_metric_is_not_retried():
    """The metric used to be called a second time without the argument."""
    calls = []

    def metric(y_true, y_score, return_per_class=False):
        """Fail inside, as a metric given a wrong dtype does."""
        calls.append(return_per_class)
        raise TypeError("bad dtype")

    with pytest.raises(TypeError, match="bad dtype"):
        _report_probabilist_each_column_bit_identical(metric, _Y, _X, None, None)
    assert calls == [True]
