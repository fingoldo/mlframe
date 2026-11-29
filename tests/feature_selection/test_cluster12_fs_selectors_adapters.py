"""12-F3 / 12-F4 / 12-F5: engineered-column count, loud empty-selection fallback and a multiplicity-corrected survivor-product bar in the fs_hybrid adapters."""

import logging

import numpy as np
import pandas as pd

from mlframe.feature_selection._benchmarks.fs_hybrid import fs_selectors as fs


def test_safe_named_engineered_column_is_counted(monkeypatch):
    """An MRMR output column with a safe name that is not an input column counts as engineered and is not a raw pick."""
    import mlframe.feature_selection.filters as filters

    class _FakeMRMR:
        """Returns one raw column and one safe-named engineered column."""

        def __init__(self, **kw):
            """Ignore the configuration."""

        def fit(self, X, y):
            """No-op fit."""
            return self

        def transform(self, X):
            """Raw ``a`` plus engineered ``a_b``."""
            return pd.DataFrame({"a": X["a"], "a_b": X["a"] * X["b"]})

    monkeypatch.setattr(filters, "MRMR", _FakeMRMR)
    X = pd.DataFrame({"a": [1.0, 2, 3, 4, 5, 6], "b": [1.0, 0, 1, 0, 1, 0]})
    sel = fs.MRMRSel(fe=True).fit(X, np.array([0, 1, 0, 1, 0, 1]))
    assert sel.n_engineered_ == 1 and sel.raw_selected_ == ["a"]


def test_empty_selection_fallback_is_flagged_and_logged(caplog):
    """The first-column fallback logs a warning and marks the adapter."""
    sel = fs.BorutaSel()
    X = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
    with caplog.at_level(logging.WARNING, logger=fs.logger.name):
        cols = fs._first_column_fallback(sel, X)
    assert cols == ["x"] and sel.empty_selection_ is True
    assert "kept no feature" in caplog.text


def test_survivor_products_bar_is_multiplicity_corrected(monkeypatch):
    """A product that clears a plain 1-SE bar but not the Bonferroni bar over the ~36 candidates is rejected."""
    import sklearn.model_selection as ms

    base = np.array([0.69, 0.70, 0.71])
    scores = iter([base] + [np.array([0.706] * 3)] * 100)
    monkeypatch.setattr(ms, "cross_val_score", lambda *a, **k: next(scores))
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 9)), columns=[f"f{i}" for i in range(9)])
    y = (X["f0"] + rng.normal(size=120) > 0).astype(int)
    kept = fs.RFECVSel("lgbm", survivor_fe=True)._survivor_products(X, y, list(X.columns))
    assert kept == []
