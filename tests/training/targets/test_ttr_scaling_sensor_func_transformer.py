"""The scaled-space extrapolation sensor runs only for TTRs with a configured ``transformer`` (z-scored T_hat), never for func/inverse_func."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from mlframe.training.targets._ttr_eval_set_scaling import _TTRWithEvalSetScaling


def test_func_ttr_does_not_emit_sigma_warning(caplog):
    """func/inverse_func TTR predicting |T_hat| > 10 in log space must not log the z-score sensor warning."""
    X = np.arange(1, 41, dtype=float).reshape(-1, 1)
    y = np.exp(X.ravel() / 2.0)
    est = _TTRWithEvalSetScaling(regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1, check_inverse=False).fit(X, y)
    caplog.set_level(logging.WARNING)
    pred = est.predict(X)
    assert pred.shape == (40,)
    assert not [r for r in caplog.records if "ttr-scaled-extrapolation-sensor" in r.getMessage()]


def test_transformer_ttr_still_warns_on_far_ood(caplog):
    """A transformer-scaled TTR still warns when the inner model emits > 10 sigma."""
    X = np.arange(40, dtype=float).reshape(-1, 1)
    est = _TTRWithEvalSetScaling(regressor=LinearRegression(), transformer=StandardScaler()).fit(X, X.ravel())
    caplog.set_level(logging.WARNING)
    est.predict(np.array([[1e6]]))
    assert [r for r in caplog.records if "ttr-scaled-extrapolation-sensor" in r.getMessage()]
