"""Warm-start early stopping must give ``max_iter`` learners per-fit increments, not running totals."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from mlframe.estimators.early_stopping import EarlyStoppingWrapper


class _Recorder(ClassifierMixin, BaseEstimator):
    """Warm-startable stub that records the ``max_iter`` of each fit."""

    seen: list = []

    def __init__(self, max_iter=100, warm_start=False):
        self.max_iter = max_iter
        self.warm_start = warm_start

    def fit(self, X, y):
        """Record the iterations this call was asked to run."""
        type(self).seen.append(self.max_iter)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        """Predict the first class."""
        return np.full(len(X), self.classes_[0])


def test_max_iter_learner_refit_gets_increment_only():
    """Total work is max_iter, not the quadratic sum of running counts."""
    _Recorder.seen = []
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = rng.integers(0, 2, 60)
    EarlyStoppingWrapper(_Recorder(), max_iter=40, warm_start_step=10, patience=100).fit(X, y)
    assert _Recorder.seen
    assert sum(_Recorder.seen) == 40
    assert set(_Recorder.seen) == {10}
