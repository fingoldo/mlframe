"""Regression tests of the p2-batch-08 findings of the 2026-11-30 feature-selection audit (20-F1 .. 31-F4)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp


# ---------------------------------------------------------------- 20-F1
def test_ks_stability_runs_in_float64() -> None:
    """The KS comparison must not quantise to float32: values near 1e9 keep their ranks and the statistic equals scipy's float64 one."""
    from mlframe.feature_selection.filters._ks_stability import ks_stability_filter

    base = 1.0e9 + np.arange(400, dtype=np.float64)
    train = pd.DataFrame({"t": base})
    test = pd.DataFrame({"t": base + 0.5})
    expected = float(ks_2samp(train["t"].to_numpy(), test["t"].to_numpy()).statistic)
    rep = ks_stability_filter(train, test, feature_cols=["t"])
    assert float(rep["ks_statistic"].iloc[0]) == pytest.approx(expected)


# ---------------------------------------------------------------- 22-F1
def test_parity_roster_is_registered_seeded_and_pruned() -> None:
    """``parity_features_`` is part of the roster contract: seeded empty on every fit and pruned with the other rosters."""
    from mlframe.feature_selection.filters._mrmr_fit_impl._fe_roster_attrs import FE_ROSTER_ATTRS, drop_from_fe_rosters, seed_empty_fe_rosters

    assert "parity_features_" in FE_ROSTER_ATTRS
    est = SimpleNamespace()
    seed_empty_fe_rosters(est)
    assert est.parity_features_ == []
    est.parity_features_ = ["p1", "p2"]
    drop_from_fe_rosters(est, {"p2"})
    assert est.parity_features_ == ["p1"]


# ---------------------------------------------------------------- 22-F2
def test_dominant_candidate_early_return_seeds_rosters(monkeypatch: pytest.MonkeyPatch) -> None:
    """When a dominant column ends the cascades early, every FE roster still exists and a previous fit's lists are gone."""
    from mlframe.feature_selection.filters._mrmr_fit_impl import _fe_stage_cascade_run as run_mod

    X = pd.DataFrame({"a": np.arange(10.0)})
    monkeypatch.setattr(run_mod, "_fe_stage_cascade_early_a", lambda *a, **k: (X, list(X.columns), None, None))
    monkeypatch.setattr(run_mod, "dominant_candidate", lambda *a, **k: "a")

    class _Recipes:
        """Recipe bag that hands out an empty dict for any family."""

        def __getattr__(self, name: str) -> dict:
            """Return an empty dict for every recipe family."""
            return {}

    est = SimpleNamespace(kfold_te_features_=["stale"])
    run_mod._run_fe_stage_cascades(est, X, None, 0, 1, np.zeros(10), lambda *a, **k: True, lambda *a, **k: True, None, _Recipes())
    assert est.kfold_te_features_ == []
    assert est.count_encoding_features_ == []
    assert est.parity_features_ == []
    assert est._gate_raw_operands_ == set()


# ---------------------------------------------------------------- 22-F3
def test_heldout_third_follows_the_cv_policy() -> None:
    """The shared held-out third is the newest rows under a temporal policy (the composite-subsumption and cat-FE passes use it)."""
    from mlframe.feature_selection.cv_policy import CVPolicy
    from mlframe.feature_selection.filters._mrmr_fit_impl._friend_graph_and_redundancy._heldout_gate import heldout_third_mask

    n = 90
    mask = heldout_third_mask(n, 0, CVPolicy("temporal", "t", timestamps=np.arange(n)))
    assert bool(mask[-30:].all()) and not bool(mask[:-30].any())
    iid = heldout_third_mask(n, 0, None)
    assert int(iid.sum()) == 30 and not bool(iid[-30:].all())


# ---------------------------------------------------------------- 22-F4
def test_densify_keeps_float64_width() -> None:
    """A nullable Float64 column densifies to float64; a Float32 one may be narrowed."""
    from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._inputs import _densify_dtype

    big = pd.Series([1.0e9 + 0.25, 1.0e9 + 0.5, pd.NA], dtype="Float64")
    assert np.dtype(_densify_dtype(big)) == np.float64
    assert np.dtype(_densify_dtype(big)).itemsize >= np.dtype(_densify_dtype(big.astype("Float32"))).itemsize


# ---------------------------------------------------------------- 23-F1 / 23-F2
def _run_partial_fit(monkeypatch: pytest.MonkeyPatch, batches: list, **attrs: object) -> tuple:
    """Stream ``batches`` of ``(X, y, w)`` through ``partial_fit`` on a stub estimator; returns ``(est, weights seen by each fit)``."""
    from mlframe.feature_selection.filters import _mrmr_partial_fit as pf

    seen: list = []

    def _fake_fit(est: object, X: pd.DataFrame, y: pd.Series, **kw: object) -> None:
        """Record the sample weights the refit receives."""
        sw = kw.get("sample_weight")
        seen.append(None if sw is None else np.asarray(sw, dtype=float).copy())

    monkeypatch.setattr(pf, "_fit_from_partial_fit", _fake_fit)
    est = SimpleNamespace(**{"partial_fit_decay": 0.0, "partial_fit_min_recompute": 100, "partial_fit_window": None, **attrs})
    for X, y, w in batches:
        pf.partial_fit(est, X, y, sample_weight=w)
    return est, seen


def _batch(n: int, w: "np.ndarray | None") -> tuple:
    """One ``(X, y, w)`` batch of ``n`` rows."""
    return pd.DataFrame({"a": np.arange(n, dtype=float)}), pd.Series(np.arange(n) % 2), w


def test_partial_fit_first_call_trims_weights_with_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """A first batch longer than the window passes only the trailing weights to the fit."""
    w = np.arange(1000, dtype=float)
    _, seen = _run_partial_fit(monkeypatch, [_batch(1000, w)], partial_fit_window=500, partial_fit_min_recompute=100)
    assert len(seen[0]) == 500 and float(seen[0][0]) == 500.0


def test_partial_fit_buffered_batch_weights_are_kept_and_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Weights of a batch that is only buffered reach the refit, and a wrong-length weight on a buffered call raises."""
    w1, w2 = np.full(50, 2.0), np.full(50, 3.0)
    _, seen = _run_partial_fit(monkeypatch, [_batch(50, w1), _batch(50, w2), _batch(50, None)], partial_fit_min_recompute=100)
    assert len(seen) == 2  # first call + the refit once 100 rows are buffered
    assert seen[1] is not None and len(seen[1]) == 150
    assert float(seen[1][0]) == 2.0 and float(seen[1][60]) == 3.0 and float(seen[1][120]) == 1.0
    with pytest.raises(ValueError, match="sample_weight length"):
        _run_partial_fit(monkeypatch, [_batch(50, None), _batch(50, np.ones(7))])


# ---------------------------------------------------------------- 24-F1
def test_batched_binning_matches_scalar_on_test_nan() -> None:
    """A test-fold NaN gets the same bin in the batched path as in the scalar path."""
    from mlframe.feature_selection.filters._orthogonal_three_gate_mi_fe import _bin_with_train_edges, _bin_with_train_edges_batched

    train = np.arange(100.0).reshape(-1, 1)
    test = np.array([[np.nan], [5.0], [99.0]])
    _, got = _bin_with_train_edges_batched(train, test, nbins=4)
    _, want = _bin_with_train_edges(train[:, 0], test[:, 0], nbins=4)
    assert got[:, 0].tolist() == want.tolist()


# ---------------------------------------------------------------- 24-F2
def test_triplet_recipe_warns_when_params_cannot_be_frozen(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """A failure to freeze the fit-time basis params is logged at WARNING (not debug) while the recipe is still built."""
    from mlframe.feature_selection.filters import _orthogonal_triplet_recipes as mod

    def _boom(*a: object, **k: object) -> None:
        """Always fail, like a degenerate column."""
        raise RuntimeError("degenerate")

    monkeypatch.setattr(mod, "_evaluate_basis_column", _boom)
    X = pd.DataFrame({"a": np.arange(20.0), "b": np.arange(20.0)[::-1], "c": np.arange(20.0) ** 2})
    with caplog.at_level(logging.WARNING):
        rec = mod._triplet_recipe_for_name("a*b*c__He2_He2_He2", X, "hermite")
    assert rec is not None
    assert any("could not freeze" in r.getMessage() and r.levelno >= logging.WARNING for r in caplog.records)


# ---------------------------------------------------------------- 25-F1
def test_pair_usability_uid_table_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The content-signature table is reset once it passes its cap instead of growing for the life of the process."""
    from mlframe.feature_selection.filters import _pair_usability_table as tab

    tab.clear()
    monkeypatch.setattr(tab, "_MAX_UIDS", 10)
    rng = np.random.default_rng(0)
    for _ in range(8):
        tab._row_ids(rng.normal(size=(6, 5)))
    assert len(tab._UIDS) <= 16
    tab.clear()


# ---------------------------------------------------------------- 27-F1
def test_unary_form_fill_is_fixed_at_fit_time() -> None:
    """A non-finite input is replaced by the discovery-rows median regardless of the batch it is replayed with."""
    from mlframe.feature_selection.filters._unary_credit_stats import apply_form
    from tests.feature_selection.gpu._ktc_oracles import fit_form

    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    form = fit_form("tanh", x)
    assert form is not None and np.isfinite(form.fill)
    single = apply_form(form, np.array([np.nan]))
    batch = apply_form(form, np.concatenate([[np.nan], np.full(50, 5.0)]))
    assert float(single[0]) == pytest.approx(form.fill) and float(batch[0]) == pytest.approx(form.fill)


def test_unary_recipe_round_trips_fill() -> None:
    """The recipe stores the fill and replays NaN to it on a one-row frame."""
    from tests.feature_selection.gpu._ktc_oracles import fit_form
    from mlframe.feature_selection.filters.engineered_recipes._unary_credit_recipes import _apply_unary_credit, build_unary_credit_recipe

    x = np.random.default_rng(1).normal(size=100)
    form = fit_form("asinh", x)
    assert form is not None
    rec = build_unary_credit_recipe(name="f", src_name="x", form=form)
    out = _apply_unary_credit(rec, pd.DataFrame({"x": [np.nan]}))
    assert float(out[0]) == pytest.approx(form.fill)


# ---------------------------------------------------------------- 27-F2
def _tied_frame() -> pd.DataFrame:
    """Two entities, three days, two rows per entity per day."""
    days = np.repeat(np.arange(3), 2)
    return pd.DataFrame({"e": ["u"] * 6, "t": days, "v": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]})


def test_expanding_and_lag_fit_are_strict_in_time() -> None:
    """Rows of one entity sharing a timestamp see the same strict past at fit time (no same-day predecessors)."""
    from mlframe.feature_selection.filters._temporal_agg_fe import generate_expanding_agg_features, generate_lag_features

    X = _tied_frame()
    enc, _ = generate_expanding_agg_features(X, ["e"], ["v"], "t", stats=["count"])
    cnt = enc.iloc[:, 0].to_numpy()
    assert cnt[2] == cnt[3] == 2.0 and cnt[4] == cnt[5] == 4.0
    lag, _ = generate_lag_features(X, ["e"], ["v"], "t", lags=[1])
    lag1 = lag.iloc[:, 0].to_numpy()
    assert lag1[2] == lag1[3] == 2.0 and lag1[4] == lag1[5] == 8.0


def test_expanding_and_lag_replay_are_strict_in_time() -> None:
    """The replay of same-timestamp test rows also ignores their same-timestamp predecessors."""
    from mlframe.feature_selection.filters._temporal_agg_fe import (
        apply_temporal_expanding,
        apply_temporal_lag,
        generate_expanding_agg_features,
        generate_lag_features,
    )

    X = _tied_frame()
    _, rec_e = generate_expanding_agg_features(X, ["e"], ["v"], "t", stats=["count"])
    _, rec_l = generate_lag_features(X, ["e"], ["v"], "t", lags=[1])
    test = pd.DataFrame({"e": ["u", "u"], "t": [9, 9], "v": [1.0, 2.0]})
    got_e = apply_temporal_expanding(test, next(iter(rec_e.values())))
    got_l = apply_temporal_lag(test, next(iter(rec_l.values())))
    assert got_e[0] == got_e[1] and got_l[0] == got_l[1]


# ---------------------------------------------------------------- 27-F3
def test_streaming_cache_not_reused_for_a_permuted_column() -> None:
    """A column with the same histogram but other row content (permuted) does not reuse the cached marginal MI."""
    from mlframe.feature_selection.filters.cat_interactions import (
        _column_content_hash,
        _column_signature,
        _restore_cached_marginal_mis,
    )

    rng = np.random.default_rng(0)
    col = rng.integers(0, 4, size=200).astype(np.int64)
    data = col.reshape(-1, 1)
    nb = np.array([4])
    cache = {
        "target_sig": "t",
        "col_signatures": {0: _column_signature(col, 4)},
        "marginal_mis": {0: 0.5},
        "col_hashes": {0: _column_content_hash(col)},
    }
    idx = np.array([0])
    same, _, _ = _restore_cached_marginal_mis(data, idx, nb, cache, 0.1, target_sig="t")
    perm, _, _ = _restore_cached_marginal_mis(rng.permutation(col).reshape(-1, 1), idx, nb, cache, 0.1, target_sig="t")
    legacy, _, _ = _restore_cached_marginal_mis(data, idx, nb, {k: v for k, v in cache.items() if k != "col_hashes"}, 0.1, target_sig="t")
    assert bool(same[0]) and not bool(perm[0]) and not bool(legacy[0])


# ---------------------------------------------------------------- 27-F4
def test_rolling_replay_uses_the_njit_kernel_and_matches_brute_force(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rolling replay scores one merged stream with the kernel and equals a brute-force window mean."""
    from mlframe.feature_selection.filters import _temporal_agg_fe_rolling as roll

    rng = np.random.default_rng(0)
    n = 60
    train = pd.DataFrame({"e": rng.choice(["a", "b"], n), "t": np.sort(rng.uniform(0, 50, n)), "v": rng.normal(size=n)})
    _, recs = roll.generate_rolling_window_agg_features(train, ["e"], ["v"], "t", windows=["5"], stats=["mean"])
    rec = next(iter(recs.values()))
    test = pd.DataFrame({"e": rng.choice(["a", "b"], 20), "t": np.sort(rng.uniform(40, 70, 20)), "v": rng.normal(size=20)})
    calls = []
    real = roll._rolling_stat_past_only_njit
    monkeypatch.setattr(roll, "_rolling_stat_past_only_njit", lambda *a: calls.append(1) or real(*a))
    got = roll.apply_temporal_rolling(test, rec)
    assert calls
    allr = pd.concat([train.assign(src=0), test.assign(src=1)], ignore_index=True)
    want = []
    for _, r in test.iterrows():
        m = allr[(allr.e == r.e) & (allr.t >= r.t - 5) & (allr.t < r.t)]
        want.append(m.v.mean() if len(m) else rec["global_prior"])
    np.testing.assert_allclose(got, np.asarray(want), rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------- 28-F2
def test_target_fold_enforces_max_cardinality_with_empty_levels() -> None:
    """Levels seen only on missing-target rows join an existing group instead of each keeping its own code."""
    from mlframe.feature_selection.filters.discretization._categorical_target_fold import fold_column_by_target

    rng = np.random.default_rng(0)
    n_lv = 300
    col = np.concatenate([rng.integers(0, 100, 4000), np.repeat(np.arange(100, n_lv), 3)]).astype(np.float64)
    y = np.concatenate([rng.integers(0, 2, 4000), np.full(3 * (n_lv - 100), -1)]).astype(np.int64)
    out = fold_column_by_target(col, y, 32)
    assert len(np.unique(out[out >= 0])) <= 32


# ---------------------------------------------------------------- 28-F3
def test_parallel_fleuret_does_not_copy_the_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """One segment hands the caller's matrix to the core (the core restores what it shuffles) instead of copying it."""
    from mlframe.feature_selection.filters import fleuret

    seen: list = []

    def _fake(**kw: object) -> tuple:
        """Capture the matrix handed to the core."""
        seen.append(kw["data_copy"])
        return 0, 1

    monkeypatch.setattr(fleuret, "get_fleuret_criteria_confidence", _fake)
    data = np.zeros((10, 3), dtype=np.int8)
    kw = dict(
        data=data,
        factors_nbins=np.array([2, 2, 2]),
        x=(0,),
        y=(2,),
        selected_vars=[],
        npermutations=2,
        bootstrapped_gain=0.1,
        max_failed=1,
        nexisting=0,
    )
    fleuret.parallel_fleuret(**kw)
    assert seen and seen[0] is data


# ---------------------------------------------------------------- 30-F1
def test_veto_chance_edges_is_independent_of_the_orders_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunking the row permutations under a tiny budget keeps the verdicts of the unchunked run."""
    from mlframe.feature_selection.shap_proxied_fs import _shap_proxy_cluster_su_chance as mod

    rng = np.random.default_rng(0)
    n = 120
    arrays = [rng.integers(0, 40, n) for _ in range(5)]
    ei = np.array([0, 0, 1, 2, 3])
    ej = np.array([1, 2, 3, 4, 4])
    full = mod.veto_chance_edges(arrays, ei, ej, 0.2)
    monkeypatch.setattr(mod, "_ORDERS_BUDGET_BYTES", 4 * n)  # one major column per chunk
    small = mod.veto_chance_edges(arrays, ei, ej, 0.2)
    assert full[0].tolist() == small[0].tolist() and full[1].tolist() == small[1].tolist()


# ---------------------------------------------------------------- 31-F2
def test_drop_column_baseline_uses_the_same_protocol_as_the_drops() -> None:
    """Noise columns get ~0 importance: the baseline is refit in-sample like every dropped fit, not the out-of-sample score of the fitted model."""
    from sklearn.tree import DecisionTreeClassifier

    from mlframe.feature_selection.wrappers._importance_methods import _drop_column

    rng = np.random.default_rng(0)
    Xtr = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    ytr = (Xtr["a"] + rng.normal(scale=1.0, size=200) > 0).astype(int)
    Xte = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    yte = (Xte["a"] + rng.normal(scale=1.0, size=200) > 0).astype(int)
    model = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
    imp = np.asarray(_drop_column(model, Xte, yte, Xtr))
    assert float(imp.min()) > -0.1


# ---------------------------------------------------------------- 31-F3
def test_structure_summary_lists_relations_of_a_partly_failed_scan() -> None:
    """Relations found by the healthy detector families are printed even when another family failed."""
    from mlframe.feature_selection.structure_discovery import DiscoveredRelation, StructureReport

    rel = DiscoveredRelation(
        kind="modular",
        columns=("a", "b"),
        parameter=7,
        mi=0.5,
        baseline_mi=0.1,
        lift=5.0,
        description="y depends on (a+b) mod 7",
    )
    text = StructureReport(relations=[rel], n_columns=2, n_integer_columns=2, skipped="failed detector family: argmax").summary()
    assert "(a+b) mod 7" in text and "argmax" in text
    assert "scan skipped" in StructureReport(relations=[], skipped="2D y").summary()


# ---------------------------------------------------------------- 31-F4
def test_noise_floor_integer_regression_target_is_not_multiclass() -> None:
    """An integer count target with dozens of levels on a large sample is a regression target."""
    from mlframe.feature_selection.wrappers._noise_floor import _infer_task_scoring

    y = np.random.default_rng(0).poisson(80, size=20000)
    assert _infer_task_scoring(y) == ("regression", "r2")
    assert _infer_task_scoring(np.arange(20000) % 5)[0] == "multiclass"
