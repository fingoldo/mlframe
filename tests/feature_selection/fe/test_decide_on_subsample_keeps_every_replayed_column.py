"""``fe_decide_on_subsample`` rebuilds EVERY engineered column of the subsample decision at full n, not only the last recipe's."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._mrmr_fit_impl._helpers import fe_decide_on_subsample


def test_all_replayed_columns_reach_the_full_frame(monkeypatch):
    """Three recipes decided on the subsample come back as three full-length columns."""
    rng = np.random.default_rng(0)
    n = 1000
    X = pd.DataFrame({"a": rng.standard_normal(n), "b": rng.standard_normal(n)})
    y = rng.integers(0, 2, n)
    names = ["e1", "e2", "e3"]
    recipes = [SimpleNamespace(name=nm) for nm in names]

    def fit_with_recipes(X_in, y_in, **_kw):
        """The family under test: appends the three engineered columns to the subsample and returns their recipes."""
        out = X_in.copy()
        for nm in names:
            out[nm] = 1.0
        return out, recipes

    values = {nm: np.full(n, float(i + 1)) for i, nm in enumerate(names)}
    monkeypatch.setattr("mlframe.feature_selection.filters.engineered_recipes.apply_recipe", lambda r, _X, **_kwargs: values[r.name])
    X_aug, got = fe_decide_on_subsample(fit_with_recipes, X, y, subsample_n=200)
    assert got == recipes
    assert list(X_aug.columns) == ["a", "b", *names]
    for i, nm in enumerate(names):
        assert len(X_aug[nm]) == n
        assert float(X_aug[nm].iloc[0]) == float(i + 1)


def _family(names, recipes, calls=None):
    """A family that appends ``names`` to whatever frame it is given and returns ``recipes``; ``calls`` records the row count of each call."""

    def fit_with_recipes(X_in, y_in, **_kw):
        """Append the engineered columns to the frame it is given and return the recipes."""
        if calls is not None:
            calls.append(len(X_in))
        out = X_in.copy()
        for nm in names:
            out[nm] = 1.0
        return out, recipes

    return fit_with_recipes


def test_eager_replays_run_on_the_edge_pool_in_recipe_order(monkeypatch):
    """Eight winners are replayed on pool threads; the appended columns keep the recipe order and each holds its own replay narrowed to float32."""
    import threading

    from mlframe.feature_selection.filters import _adaptive_nbins

    rng = np.random.default_rng(1)
    n = 1000
    X = pd.DataFrame({"a": rng.standard_normal(n), "b": rng.standard_normal(n)})
    y = rng.integers(0, 2, n)
    names = [f"e{i}" for i in range(8)]
    recipes = [SimpleNamespace(name=nm) for nm in names]
    threads = set()

    def replay(r, _X, **_kwargs):
        """The column of recipe ``r``, noting the thread that replayed it."""
        threads.add(threading.current_thread().name)
        return np.full(n, float(names.index(r.name)) + 0.5, dtype=np.float64)

    monkeypatch.setattr(_adaptive_nbins, "_resolve_edge_jobs", lambda _j, k: min(4, k))
    monkeypatch.setattr("mlframe.feature_selection.filters.engineered_recipes.apply_recipe", replay)
    X_aug, got = fe_decide_on_subsample(_family(names, recipes), X, y, subsample_n=200)
    assert got == recipes
    assert list(X_aug.columns) == ["a", "b", *names]
    for i, nm in enumerate(names):
        assert X_aug[nm].dtype == np.float32
        assert np.all(X_aug[nm].to_numpy() == np.float32(i + 0.5))
    assert threading.current_thread().name not in threads, "the replays ran on the calling thread, not on the pool"


def test_a_failing_replay_names_its_recipe_and_falls_back_to_the_full_decision(monkeypatch, caplog):
    """A replay that raises on the pool is reported with its recipe's name and the decision is re-run on all rows."""
    import logging

    from mlframe.feature_selection.filters import _adaptive_nbins

    rng = np.random.default_rng(2)
    n = 1000
    X = pd.DataFrame({"a": rng.standard_normal(n), "b": rng.standard_normal(n)})
    y = rng.integers(0, 2, n)
    names = [f"e{i}" for i in range(6)]
    recipes = [SimpleNamespace(name=nm) for nm in names]

    def replay(r, _X, **_kwargs):
        """Zeros, except recipe ``e3``, which raises."""
        if r.name == "e3":
            raise ValueError("broken recipe")
        return np.zeros(n)

    calls: list = []
    monkeypatch.setattr(_adaptive_nbins, "_resolve_edge_jobs", lambda _j, k: min(4, k))
    monkeypatch.setattr("mlframe.feature_selection.filters.engineered_recipes.apply_recipe", replay)
    with caplog.at_level(logging.WARNING):
        X_aug = fe_decide_on_subsample(_family(names, recipes, calls), X, y, subsample_n=200)[0]
    assert calls == [200, n], "the decision was not re-run on all rows after the failed replay"
    assert any("full-n replay failed for 'e3'" in rec.getMessage() for rec in caplog.records)
    assert list(X_aug.columns) == ["a", "b", *names]
