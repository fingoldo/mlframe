"""Drop-column train/held-out protocol, weighted SFFS swap scoring and the RFECV end-of-search optimizer plot."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from mlframe.feature_selection.wrappers._importance_methods import _drop_column
from mlframe.feature_selection.wrappers.rfecv._fit import _render_final_optimizer_plot
from mlframe.feature_selection.wrappers.rfecv._sffs import _weighted_cv_scores
from mlframe.models.optimization import OptimizationProgressPlotting


class _RowRecorder:
    """Estimator stub that records the row counts it is fit and scored on."""

    fit_rows: list = []
    score_rows: list = []

    def __init__(self):
        """No parameters."""

    def get_params(self, deep=True):
        """Return no params (sklearn clone contract)."""
        return {}

    def set_params(self, **p):
        """Accept no params (sklearn clone contract)."""
        return self

    def fit(self, X, y, sample_weight=None):
        """Record the number of fit rows."""
        type(self).fit_rows.append(len(X))
        return self

    def score(self, X, y):
        """Record the number of scored rows and return a constant."""
        type(self).score_rows.append(len(X))
        return 0.5


def test_drop_column_fits_on_train_rows_and_scores_on_held_out_rows():
    """With train_target the baseline and every drop fit on the training rows and score the held-out rows."""
    _RowRecorder.fit_rows, _RowRecorder.score_rows = [], []
    train = pd.DataFrame(np.arange(40).reshape(20, 2), columns=["a", "b"])
    test = train.iloc[:6]
    out = _drop_column(_RowRecorder(), test, np.zeros(6), train, train_target=np.zeros(20))
    assert len(out) == 2
    assert _RowRecorder.fit_rows == [20, 20, 20]
    assert _RowRecorder.score_rows == [6, 6, 6]


def test_drop_column_without_train_target_keeps_same_data_protocol():
    """Without train_target the legacy protocol (fit and score on ``data``) is unchanged."""
    _RowRecorder.fit_rows, _RowRecorder.score_rows = [], []
    test = pd.DataFrame(np.arange(12).reshape(6, 2), columns=["a", "b"])
    _drop_column(_RowRecorder(), test, np.zeros(6), test)
    assert _RowRecorder.fit_rows == [6, 6, 6]


class _WeightedMean:
    """Estimator stub that remembers the weights it was fit with."""

    def __init__(self):
        """No parameters."""

    def get_params(self, deep=True):
        """Return no params (sklearn clone contract)."""
        return {}

    def set_params(self, **p):
        """Accept no params (sklearn clone contract)."""
        return self

    def fit(self, X, y, sample_weight=None):
        """Store the fit weights."""
        self.fit_sw = np.asarray(sample_weight)
        return self


def test_weighted_cv_scores_forward_fold_test_weights_to_the_scorer():
    """The scorer receives the fold-test slice of the sample weights, and fits the fold-train slice."""
    seen = []

    def scorer(est, X, y, sample_weight=None):
        """Record the weights seen by the scorer."""
        seen.append(np.asarray(sample_weight))
        return float(np.sum(sample_weight))

    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.arange(6)
    sw = np.arange(1.0, 7.0)
    scores = _weighted_cv_scores(_WeightedMean(), X, y, KFold(3), scorer, sw, None)
    assert len(seen) == 3
    assert [s.tolist() for s in seen] == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    assert scores.tolist() == [3.0, 7.0, 11.0]


class _PlotSpy:
    """Optimizer stub counting plot_final calls."""

    def __init__(self, plotting):
        """Store the plotting mode."""
        self.plotting = plotting
        self.calls = 0

    def plot_final(self):
        """Count the call."""
        self.calls += 1


def test_rfecv_draws_final_optimizer_plot_only_in_final_mode():
    """Final mode draws once; other modes and a missing optimizer draw nothing."""
    final = _PlotSpy(OptimizationProgressPlotting.Final)
    none = _PlotSpy(OptimizationProgressPlotting.No)
    _render_final_optimizer_plot(SimpleNamespace(Optimizer=final))
    _render_final_optimizer_plot(SimpleNamespace(Optimizer=none))
    _render_final_optimizer_plot(SimpleNamespace(Optimizer=None))
    assert final.calls == 1
    assert none.calls == 0
