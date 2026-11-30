"""Audit 33-F1: the fallback shap explainer must receive ``link=`` (not the unknown ``links=`` kwarg)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_fallback_explainer_accepts_forest_model() -> None:
    """A RandomForest is rejected by tree_shap, so the shap.Explainer fallback runs and must not raise TypeError on ``links``."""
    pytest.importorskip("shap")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import KFold

    from mlframe.inference.explainability import compute_shap_on_cv

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((60, 3)), columns=list("abc"))
    y = pd.Series((X["a"] > 0).astype(int))
    out = compute_shap_on_cv(
        X,
        y,
        RandomForestClassifier,
        {"n_estimators": 5, "max_depth": 3, "random_state": 0},
        KFold(2),
        show_oos_metrics=False,
        plot=False,
    )
    assert len(out[0]) == 2  # one SHAP block per KFold(2) fold, so the fallback explainer ran on both
