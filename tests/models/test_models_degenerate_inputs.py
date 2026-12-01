"""Degenerate inputs: constant trial targets, NaN redundancy probe, rrf streaming, stepwise NaN start, Final plotting, catboost space."""

import numpy as np
import pytest

from mlframe.models.ensembling.predict import _validate_streaming_method
from mlframe.models.ensembling.selection import stepwise_ensemble_selection
from mlframe.models.lgbm_defaults import _estimate_feature_redundancy
from mlframe.models.tuning_catboost import _catboost_default_params


def test_prepare_trials_dataset_keeps_constant_target(monkeypatch):
    """A constant objective across trials must not drop the target column."""
    pytest.importorskip("pyutilz.db")
    from pyutilz import db as db_mod

    rows = [(i, "n", {"a": i, "b": 1}, {"obj": 0.0}) for i in range(5)]
    monkeypatch.setattr(db_mod, "safe_execute", lambda *a, **k: rows)
    from mlframe.models.tuning_rules import prepare_trials_dataset

    df, _cats = prepare_trials_dataset("exp", "obj")
    assert "target" in df.columns
    assert "b" not in df.columns
    assert "a" in df.columns


def test_redundancy_probe_survives_nan_columns():
    """Pairwise-complete correlation: NaNs in every column do not zero the redundancy score of duplicated columns."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=(300, 5))
    X = np.hstack([base, base + 0.01 * rng.normal(size=base.shape)])
    X[rng.random(X.shape) < 0.05] = np.nan
    assert _estimate_feature_redundancy(X) > 0.1


def test_redundancy_probe_handles_object_dtype():
    """An object-dtype matrix of numbers no longer raises."""
    X = np.random.default_rng(1).normal(size=(50, 4)).astype(object)
    assert 0.0 <= _estimate_feature_redundancy(X) <= 1.0


def test_streaming_rrf_raises_not_implemented():
    """rrf reaches its explanatory NotImplementedError rather than the unknown-method ValueError."""
    with pytest.raises(NotImplementedError, match="rrf"):
        _validate_streaming_method("rrf")


def test_stepwise_selection_rejects_nonfinite_start_score():
    """A metric that returns NaN on the best single model raises instead of returning a degenerate walk."""
    stacked = np.random.default_rng(0).random((3, 40))
    y = np.random.default_rng(1).integers(0, 2, 40)
    with pytest.raises(ValueError, match="stepwise_ensemble_selection"):
        stepwise_ensemble_selection(stacked, y, metric=lambda yt, p: float("nan"))


def test_catboost_default_space_has_no_unreachable_exact_leaf_method():
    """'Exact' needs a loss_function the default space never sets, so it is not offered."""
    params = _catboost_default_params(False, False)
    assert params["leaf_estimation_method"]
    assert "Exact" not in params["leaf_estimation_method"]


def test_final_plotting_renders_once_at_end(monkeypatch):
    """OptimizationProgressPlotting.Final plots exactly once after the search."""
    from mlframe.models import _optimization_search as search_mod
    from mlframe.models._optimization_shared import OptimizationProgressPlotting
    from mlframe.models.optimization import optimize_finite_onedimensional_search_space

    calls = []
    monkeypatch.setattr(search_mod, "plot_search_state", lambda **kw: calls.append(kw))
    optimize_finite_onedimensional_search_space(
        np.arange(12),
        eval_candidate_func=lambda c: float(-((c - 6) ** 2)),
        max_fevals=6,
        init_num_samples=3,
        model_name="ETR",
        model_params={},
        plotting=OptimizationProgressPlotting.Final,
        random_state=0,
    )
    assert len(calls) == 1
