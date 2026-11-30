"""Regression tests for the p2-batch-14 audit findings (51-F3..F11, 52-F1..F3)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def _boom(*args, **kwargs):
    """Raise to simulate a failing step."""
    raise RuntimeError("boom")


def test_event_proximity_metadata_not_written_on_failure(monkeypatch):
    """51-F3: a failing step must not leave its replay config on metadata."""
    from mlframe.training.pipeline import _event_proximity_decay_composite_fe as m

    monkeypatch.setattr(m, "event_proximity_decay_features", _boom)
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    ts = pd.date_range("2024-01-01", periods=3)
    cfg = SimpleNamespace(event_proximity_decay_event_dates=[pd.Timestamp("2024-01-02")])
    md: dict = {}
    out = m.apply_event_proximity_decay_composite_fe(df, None, None, cfg, ts, np.arange(3), None, None, metadata=md)
    assert out[0] is df
    assert md == {}


def test_ma_crossover_metadata_not_written_on_failure_and_timestamps_used(monkeypatch):
    """51-F3/51-F4: metadata only after success; timestamps order the global series when group_ids is None."""
    from mlframe.training.pipeline import _ma_crossover_composite_fe as m

    cfg = SimpleNamespace(ma_crossover_columns=["v"], ma_crossover_windows=[2, 3])
    rng = np.random.default_rng(0)
    v = rng.normal(size=12)
    ts = np.arange(12)
    perm = rng.permutation(12)
    df_sorted = pd.DataFrame({"v": v})
    df_shuf = pd.DataFrame({"v": v[perm]})
    md: dict = {}
    sorted_out = m.apply_ma_crossover_composite_fe(df_sorted, None, None, cfg, None, ts, np.arange(12), None, None, metadata=md)[0]
    assert md["ma_crossover_windows"] == [2, 3]
    shuf_out = m.apply_ma_crossover_composite_fe(df_shuf, None, None, cfg, None, ts[perm], np.arange(12), None, None)[0]
    new_cols = [c for c in sorted_out.columns if c != "v"]
    assert new_cols
    np.testing.assert_allclose(shuf_out[new_cols].to_numpy(), sorted_out[new_cols].to_numpy()[perm])

    monkeypatch.setattr(m, "ma_crossover_features", _boom)
    md2: dict = {}
    m.apply_ma_crossover_composite_fe(df_sorted, None, None, cfg, None, ts, np.arange(12), None, None, metadata=md2)
    assert md2 == {}


def test_nearest_past_join_metadata_not_written_on_failure(monkeypatch):
    """51-F3: nearest-past-join persists its config only when the train split got the join."""
    from mlframe.training.pipeline import _nearest_past_join_composite_fe as m

    monkeypatch.setattr(m, "nearest_past_join", _boom)
    left = pd.DataFrame({"t": [1, 2], "k": [1, 1]})
    right = pd.DataFrame({"t": [0, 1], "k": [1, 1], "x": [1.0, 2.0]})
    cfg = SimpleNamespace(nearest_past_join_on="t", nearest_past_join_by=["k"])
    md: dict = {}
    out = m.apply_nearest_past_join_composite_fe(left, None, None, cfg, right, metadata=md)
    assert out[0] is left
    assert md == {}


def test_categorical_powerset_metadata_not_written_on_failure(monkeypatch):
    """51-F3: the powerset step does not claim columns on metadata when it failed."""
    from mlframe.training.pipeline import _categorical_composite_fe as m

    monkeypatch.setattr(m, "categorical_powerset_concat", _boom)
    df = pd.DataFrame({"a": pd.Categorical(list("xyxy")), "b": pd.Categorical(list("pqpq"))})
    cfg = SimpleNamespace(categorical_powerset_concat_enabled=True)
    md: dict = {}
    out = m.apply_categorical_composite_fe(df, None, None, cfg, None, md)
    assert out[0] is df
    assert "categorical_powerset_concat_columns" not in md


def test_fit_common_accepts_eval_set_none():
    """51-F5: eval_set=None means no validation instead of a TypeError."""
    from mlframe.training.neural.base._base_fit import _FitMixin

    class _Stop(Exception):
        """Sentinel raised once the eval_set handling is passed."""

    class _Stub(_FitMixin):
        """Mixin stub that stops right after the eval_set normalisation."""

        def _encode_emb_text_fit(self, X, eval_set, fit_params):
            """No-op prep."""
            return X, eval_set

        def _factorize_cats_fit(self, X, eval_set, fit_params, is_partial_fit=False):
            """No-op prep."""
            return X, eval_set

        def _fit_step_seed_and_validate(self, X, y, eval_set):
            """No-op validation."""

        def _fit_step_dm_params(self, y):
            """Stop the fit here."""
            raise _Stop

    with pytest.raises(_Stop):
        _Stub().fit(np.zeros((3, 2)), np.zeros(3), eval_set=None)


def test_pipeline_signature_get_params_failure_does_not_leak():
    """51-F6: a first step without get_params but with random_state no longer raises UnboundLocalError."""
    from mlframe.training.pipeline._pipeline_cache import _pipeline_signature_for_cache

    class _NoParams:
        """Transformer without get_params but with a seed attribute."""

        random_state = 7

    pipe = SimpleNamespace(steps=[("a", _NoParams())])
    assert "random_state=7" in _pipeline_signature_for_cache(pipe)


def test_fit_with_optional_kwargs_warns_when_dropping(caplog):
    """51-F7: dropping groups/sample_weight is logged at WARNING."""
    import logging

    from mlframe.training.pipeline._pipeline_fit_state import _fit_with_optional_kwargs

    def _fn(X, y, **kw):
        """Fit that rejects any kwarg with a ValueError."""
        if kw:
            raise ValueError("got an unexpected keyword argument 'groups'")
        return "ok"

    with caplog.at_level(logging.WARNING):
        out = _fit_with_optional_kwargs(_fn, 1, 2, groups=[1], sample_weight=None, wants_sw=False, sw_kwarg="sample_weight")
    assert out == "ok"
    assert any("WITHOUT" in r.getMessage() for r in caplog.records)


def test_adaptive_sam_perturbation_uses_squared_weights():
    """51-F8: adaptive SAM e_w = w^2 * g * rho / ||w * g||."""
    torch = pytest.importorskip("torch")
    from mlframe.training.neural._sam_optimizer import SAM

    p = torch.nn.Parameter(torch.tensor([2.0]))
    sam = SAM(torch.optim.SGD([p], lr=0.1), rho=0.1, adaptive=True)
    p.grad = torch.tensor([1.0])
    sam.first_step()
    assert float(p.item()) == pytest.approx(2.0 + 4.0 * 1.0 * 0.1 / 2.0, rel=1e-5)


def _pu_data(n=600, seed=0):
    """Synthetic PU data with biased rows (positives only) and unbiased rows."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    is_ub = rng.random(n) < 0.5
    keep = is_ub | (y == 1)
    return X[keep], y[keep], is_ub[keep]


def test_pu_unbiased_only_subsets_sample_weight():
    """51-F10: sample_weight is subset by is_unbiased in the unbiased_only strategy."""
    from sklearn.linear_model import LogisticRegression

    from mlframe.training.pu_learning import PULearningWrapper

    X, y, ub = _pu_data()
    w = np.ones(len(y))
    est = PULearningWrapper(LogisticRegression(), strategy="unbiased_only").fit(X, y, ub, sample_weight=w)
    assert est is not None
    assert len(w) == len(y) and int(ub.sum()) < len(y)  # the weight vector is longer than the unbiased subset it must be cut to


def test_pu_elkan_noto_c_estimated_on_heldout_positives():
    """51-F9: the proxy never sees the positives c is estimated on, so a memorising proxy does not give c=1."""
    from sklearn.tree import DecisionTreeClassifier

    from mlframe.training.pu_learning import PULearningWrapper

    X, y, ub = _pu_data(1500)
    insample = PULearningWrapper(DecisionTreeClassifier(random_state=0), strategy="elkan_noto", c_holdout_fraction=0.0, min_c_warn=0.0).fit(X, y, ub)
    held = PULearningWrapper(DecisionTreeClassifier(random_state=0), strategy="elkan_noto", min_c_warn=0.0).fit(X, y, ub)
    assert insample.c_ > 0.99
    assert held.c_ < insample.c_


def test_ranker_fit_failure_restores_global_torch_rng():
    """51-F11: a fit that raises before training must not leave the global torch RNG seeded."""
    torch = pytest.importorskip("torch")
    from mlframe.training.neural.ranker import MLPRanker

    X = pd.DataFrame(np.random.default_rng(0).normal(size=(4, 2)), columns=["a", "b"])
    y = np.array([0.0, 1.0, 0.0, 1.0])
    gid = np.arange(4)  # every query has a single doc: no usable queries
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        MLPRanker(random_state=123).fit(X, y, gid)
    assert torch.equal(before, torch.get_rng_state())


def test_polars_regression_rate_ignores_nan():
    """52-F1: NaN regression values are missing, so the bin mean and n_obs skip them."""
    pl = pytest.importorskip("polars")
    from mlframe.training.targets._target_temporal_audit_aggregate import _aggregate_by_time_polars

    df = pl.DataFrame({"t": pd.to_datetime(["2024-01-01"] * 3), "y": [1.0, float("nan"), 3.0]})
    agg = _aggregate_by_time_polars(df, "t", "y", "day", target_type="regression")
    assert float(agg["target_rate"].iloc[0]) == pytest.approx(2.0)
    assert int(agg["n_obs"].iloc[0]) == 2


def test_pipeline_cache_limit_recovers_after_ram_dip(monkeypatch):
    """52-F2: a transient zero budget evicts for that call only; the configured limit is kept."""
    from mlframe.training.strategies import pipeline_cache as pc

    cache = pc.PipelineCache(verbose=False, bytes_limit=10**9)
    monkeypatch.setattr(pc, "_resolve_pipeline_cache_budget", lambda fraction=None: 0)
    cache.set("a", pd.DataFrame({"x": [1]}), None, None)
    assert cache._bytes_limit == 10**9
    monkeypatch.setattr(pc, "_resolve_pipeline_cache_budget", lambda fraction=None: 10**9)
    cache.set("b", pd.DataFrame({"x": [1]}), None, None)
    cache.set("c", pd.DataFrame({"x": [1]}), None, None)
    assert cache.has("b") and cache.has("c")


def test_arg_fingerprint_covers_columns_and_middle_rows():
    """52-F3: frames differing only in column names or in middle object rows get different fingerprints."""
    from mlframe.training.suite_artefact_cache import _arg_fingerprint

    a = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    b = a.rename(columns={"x": "z"})
    assert _arg_fingerprint(a) != _arg_fingerprint(b)
    n = 5000
    o1 = pd.DataFrame({"s": ["a"] * n})
    o2 = o1.copy()
    o2.loc[2500, "s"] = "b"
    assert _arg_fingerprint(o1) != _arg_fingerprint(o2)
