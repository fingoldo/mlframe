"""Regression tests for the 2026-11-30 audit batch p2-batch-13 (46-F1..F4, 47-F1..F5, 48-F3..F8, 49-F1)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor


# ---------------------------------------------------------------- 46-F1
def test_46_f1_quantile_complement_grid_has_no_near_duplicates() -> None:
    """A decreasing-inverse transform fits exactly the requested levels (complements collapse onto them, no 0.09999999999999998 head)."""
    from sklearn.ensemble import GradientBoostingRegressor

    from mlframe.training.composite.quantile import CompositeQuantileEstimator

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"base": rng.uniform(1.0, 2.0, 120), "f": rng.normal(size=120)})
    y = 1.0 / (0.3 * X["f"].to_numpy() + 1.0 / X["base"].to_numpy() + 3.0)
    est = CompositeQuantileEstimator(
        base_estimator=GradientBoostingRegressor(n_estimators=3, loss="quantile", alpha=0.5),
        transform_name="reciprocal_residual",
        base_column="base",
        quantiles=(0.1, 0.25, 0.5, 0.75, 0.9),
    )
    est.fit(X, y)
    assert len(est.estimators_) == 5


# ---------------------------------------------------------------- 46-F2
def test_46_f2_pairwise_fallback_never_materialises_all_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wide group is subsampled by direct pair draws; ``np.triu_indices`` is never asked for the full m(m-1)/2 grid."""
    from mlframe.training.composite import ranking

    real = np.triu_indices

    def guarded(m: int, k: int = 0):
        """Refuse to materialise a large triangular index grid."""
        assert m <= 200, "all pairs materialised"
        return real(m, k)

    monkeypatch.setattr(ranking.np, "triu_indices", guarded)
    m = 3000
    rng = np.random.default_rng(0)
    est = ranking.CompositeRankEstimator(base_column="b")
    Xn = rng.normal(size=(m, 3))
    d, lab = est._build_pairs(Xn, rng.normal(size=m), np.zeros(m, dtype=int))
    assert d.shape == (ranking._MAX_PAIRS_PER_GROUP, 3) and lab.shape[0] == d.shape[0]
    ii, jj = ranking._sample_distinct_pairs(rng, m, 500)
    assert bool((ii < jj).all()) and len(set(zip(ii.tolist(), jj.tolist()))) == 500


# ---------------------------------------------------------------- 46-F3
def test_46_f3_pseudo_rows_scored_only_by_models_that_never_saw_them() -> None:
    """A wrong pseudo-label is not reproduced: fold-models trained on a pseudo row are masked out of that row's score."""
    from mlframe.training.composite.pseudo_labeling import PseudoLabelingLoop

    x_real = np.linspace(0.0, 1.0, 40).reshape(-1, 1)
    x_pseudo = np.array([[0.505]])
    loop = PseudoLabelingLoop(estimator_factory=lambda: KNeighborsRegressor(n_neighbors=1), n_splits=5, random_state=0)
    X_all = np.vstack([x_real, x_pseudo])
    y_all = np.concatenate([x_real[:, 0], [100.0]])
    mean, _ = loop._fold_ensemble_score(X_all, y_all, x_pseudo, sample_weight=np.ones(41), pseudo_src=np.array([0]))
    assert float(mean[0]) < 10.0  # pre-fix: ~4/5 of the models memorised the 100.0 label


# ---------------------------------------------------------------- 46-F4
def test_46_f4_simplex_fit_rejects_non_finite_rows() -> None:
    """A NaN part in a composition row raises instead of silently becoming a uniform 1/K target."""
    from mlframe.training.composite.simplex import CompositeSimplexEstimator

    rng = np.random.default_rng(0)
    y = rng.dirichlet(np.ones(3), size=30)
    y[4, 1] = np.nan
    est = CompositeSimplexEstimator(base_estimator=LinearRegression())
    with pytest.raises(ValueError, match="non-finite"):
        est.fit(rng.normal(size=(30, 2)), y)


# ---------------------------------------------------------------- 47-F1
class _Const(BaseEstimator, RegressorMixin):
    """Constant predictor used as a blend component."""

    def __init__(self, c: float = 0.0) -> None:
        """Store the constant."""
        self.c = c

    def fit(self, X, y, sample_weight=None):
        """No-op fit."""
        return self

    def predict(self, X):
        """Return the constant for every row."""
        return np.full(len(X), self.c)


def test_47_f1_nnls_weights_honour_sample_weight() -> None:
    """The NNLS solve minimises the weighted squared error: heavy rows (y=0) pull the weight of the c=10 component down."""
    from mlframe.training.core._phase_composite_post_xt_ensemble._phase_composite_post_xt_mtr_oof import compute_mtr_oof_nnls_weights

    n = 100
    y = np.where(np.arange(n) % 2 == 0, 0.0, 10.0).reshape(-1, 1)
    sw = np.where(y[:, 0] == 0.0, 1000.0, 1.0)
    X = pd.DataFrame({"a": np.arange(n, dtype=float)})
    w_un = compute_mtr_oof_nnls_weights([_Const(0.0), _Const(10.0)], X, y)
    w_w = compute_mtr_oof_nnls_weights([_Const(0.0), _Const(10.0)], X, y, sample_weight=sw)
    assert w_un is not None and w_w is not None
    assert float(w_un[1, 0]) == pytest.approx(0.5, abs=0.05)
    assert float(w_w[1, 0]) < 0.1


# ---------------------------------------------------------------- 47-F2
def test_47_f2_grouped_target_without_group_disjoint_split_proceeds() -> None:
    """With groups supplied but too few of them, the ceiling is unmeasurable: ``proceed``, never a random (group-leaking) holdout."""
    from mlframe.training.core._achievable_ceiling import measure_achievable_ceiling

    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "y": x + rng.normal(scale=0.1, size=n)})
    v = measure_achievable_ceiling(df=df, target_col="y", feature_cols=["x"], y_train=df["y"].to_numpy(), group_ids_train=np.arange(n) % 3)
    assert v["decision"] == "proceed" and "group-disjoint" in v["reason"]


# ---------------------------------------------------------------- 47-F3
def test_47_f3_drift_cache_not_reused_for_a_different_frame_with_recycled_id() -> None:
    """A cache entry built from another (freed) frame is not trusted when its id key collides with a new frame."""
    from mlframe.training.core._phase_drift_snapshot import _compute_drift_rows

    ctx = SimpleNamespace(_cat_drift_implode_cache={})
    tr1 = pl.DataFrame({"c": ["a", "b"]})
    tr2 = pl.DataFrame({"c": ["x", "y"]})
    va = pl.DataFrame({"c": ["a", "x"]})
    pairs = [("c", 2)]
    _compute_drift_rows(tr1, va, va, pairs, ctx)
    (key,) = list(ctx._cat_drift_implode_cache)
    ctx._cat_drift_implode_cache[(id(tr2), key[1])] = ctx._cat_drift_implode_cache[key]  # simulate id recycling
    rows = _compute_drift_rows(tr2, va, va, pairs, ctx)
    assert rows == [("c", 2, 1, 1)]  # only "a" is unseen in tr2; the stale tr1 sets would say only "x"


# ---------------------------------------------------------------- 47-F4
def test_47_f4_lag_predict_injection_failure_warns(caplog: pytest.LogCaptureFixture) -> None:
    """A malformed dummy_baselines entry is logged at WARNING (not DEBUG) when it drops lag_predict."""
    from mlframe.training.core._phase_composite_post_xt_ensemble import _inject_lag_predict

    meta = {"dummy_baselines": {"tt": {"y": {"extras": {"lag_predict": "not-a-dict"}}}}}
    with caplog.at_level(logging.WARNING):
        _inject_lag_predict([], [], meta, "tt", "y", None)
    assert any(r.levelno >= logging.WARNING and "lag_predict injection failed" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------- 47-F5
def _ens(**metrics_by_split: dict) -> SimpleNamespace:
    """Build a score_ensemble-like result namespace with the given per-split metrics."""
    return SimpleNamespace(metrics=dict(metrics_by_split))


def test_47_f5_chooser_falls_through_to_metric_every_flavour_has() -> None:
    """A flavour lacking the first probe's metric is not silently excluded: the chooser falls to a probe covering all candidates."""
    from mlframe.training.core._ensemble_chooser import _choose_ensemble_flavour_and_surface

    ens = {
        "A": _ens(oof={"roc_auc": 0.8}, val={"brier": 0.20}),
        "B": _ens(oof={"roc_auc": 0.7}, val={"brier": 0.21}),
        "C": _ens(val={"brier": 0.10}),
    }
    probes = [("oof", "roc_auc", "higher"), ("val", "brier", "lower")]
    assert _choose_ensemble_flavour_and_surface(ens, rank_metric_candidates=probes) == ("C", "val")


def test_47_f5_chooser_partial_coverage_names_excluded_flavours(caplog: pytest.LogCaptureFixture) -> None:
    """When no probe covers every candidate the partial winner is still returned but the excluded flavours are logged."""
    from mlframe.training.core._ensemble_chooser import _choose_ensemble_flavour_and_surface

    ens = {"A": _ens(oof={"roc_auc": 0.8}), "B": _ens(oof={"roc_auc": 0.7}), "C": _ens(oof={"ice": 0.1})}
    with caplog.at_level(logging.WARNING):
        out = _choose_ensemble_flavour_and_surface(ens, rank_metric_candidates=[("oof", "roc_auc", "higher")])
    assert out == ("A", "oof")
    assert any("excludes flavour" in r.getMessage() and "'C'" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------- 48-F3
def test_48_f3_multi_target_float_preds_are_not_stacked_suite_wide() -> None:
    """Two original regression targets of different shapes: no suite-wide stack (which raised), per-target results kept."""
    from mlframe.training.core._predict_main_from_models import _predict_from_model_len_all_probs

    a, b = np.ones(5), np.ones((5, 3))
    results: dict = {}
    _predict_from_model_len_all_probs(
        [],
        False,
        results,
        {},
        {},
        {},
        {},
        {},
        [],
        [a, b],
        {("regression", "A"): [a], ("regression", "B"): [b]},
    )
    assert "ensemble_predictions" not in results
    assert set(results["per_target_predictions"]) == {"regression_A", "regression_B"}


# ---------------------------------------------------------------- 48-F4
def test_48_f4_recurrent_rerun_blends_only_real_members_and_restamps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Old simple-ensemble entries are not blended as members; rebuilt entries replace them and the chosen flavour is re-stamped."""
    import mlframe.models.ensembling as ensembling
    from mlframe.training.core._phase_recurrent import _rerun_ensemble_with_recurrent

    def member(name: str) -> SimpleNamespace:
        """A trained-member stub with 4-row val/test predictions."""
        return SimpleNamespace(model_name=name, val_preds=np.zeros(4), test_preds=np.zeros(4), train_preds=None)

    old_ens = SimpleNamespace(model_name="EnsARITHM old", name="arithm", val_preds=np.zeros(4), test_preds=np.zeros(4), train_preds=None)
    seen: dict = {}

    def fake_score_ensemble(*_args, models_and_predictions, **kw):
        """Capture the member list and return one rebuilt flavour."""
        seen["members"] = list(models_and_predictions)
        return {"harm": SimpleNamespace(metrics={"val": {"rmse": 1.0}})}

    monkeypatch.setattr(ensembling, "score_ensemble", fake_score_ensemble)
    ctx = SimpleNamespace(
        models={"tt": {"y": [member("lgb"), member("lstm"), old_ens]}},
        ensembles={"tt": {"y": {"arithm": object()}}},
        metadata={},
        train_idx=np.arange(4),
        val_idx=np.arange(4),
        test_idx=np.arange(4),
        verbose=False,
        sample_weights=None,
        group_ids=None,
        model_name="m",
    )
    assert _rerun_ensemble_with_recurrent(ctx=ctx, target_type="tt", target_name="y", target_values=np.arange(4.0)) is True
    assert [m.model_name for m in seen["members"]] == ["lgb", "lstm"]
    names = [m.model_name for m in ctx.models["tt"]["y"]]
    assert "EnsARITHM old" not in names and any(n.startswith("EnsHARM") for n in names)
    assert ctx.metadata["ensembles_chosen"]["simple"]["tt"]["y"] == "harm"


# ---------------------------------------------------------------- 48-F5
def test_48_f5_release_scrubs_three_tuple_recurrent_cache_keys() -> None:
    """The recurrent numpy cache (keys ``(split, id, cols_sig)``) is emptied on a polars release so a recycled id cannot serve stale features."""
    from mlframe.training.core._phase_train_one_target_dataset_cache import _release_ctx_polars_frames

    frame = pl.DataFrame({"a": [1.0, 2.0]})
    ctx = SimpleNamespace(
        train_df_polars=frame,
        val_df_polars=None,
        test_df_polars=None,
        _recurrent_numpy_cache={("val", id(frame), ("a",)): np.zeros(2)},
        _pandas_view_cache={},
        artifacts={},
    )
    _release_ctx_polars_frames(ctx, 0.0, 0.0, verbose=False, reason="t")
    assert ctx._recurrent_numpy_cache == {}


# ---------------------------------------------------------------- 48-F6
def test_48_f6_conformal_centres_on_heldout_recalibrated_calib_preds(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a point recalibration the conformal step reads held-out ``g(calib_preds)``, not the pre-recalibration predictions."""
    import mlframe.training._conformal_finalize as cf
    from mlframe.training.core._phase_finalize_calibration import _recalibrate_one_entry, _regression_conformal_report

    rng = np.random.default_rng(0)
    cp = rng.uniform(0, 1, 200)
    ct = 3.0 * cp + rng.normal(scale=0.05, size=200)  # strongly biased scale -> recalibration gains a lot
    entry = SimpleNamespace(
        calib_preds=cp.copy(),
        calib_target=ct,
        model=LinearRegression().fit(cp.reshape(-1, 1), cp),
        test_preds=cp[:20].copy(),
        test_target=ct[:20],
        val_preds=None,
        train_preds=None,
        oof_preds=None,
        train_target=None,
    )
    assert _recalibrate_one_entry(entry, 0, "reg", "y", "isotonic", 0.0) is not None
    seen: dict = {}

    def fake_report(**kw):
        """Capture the kwargs the conformal report is built from."""
        seen.update(kw)
        return {"intervals": None}

    monkeypatch.setattr(cf, "conformal_regression_report", fake_report)
    _regression_conformal_report(entry, "reg", "y", (0.1,), "normalized", "iid")
    assert not np.allclose(seen["y_pred_cal"], cp)
    assert float(np.mean(np.abs(seen["residuals_cal"]))) < float(np.mean(np.abs(ct - cp)))


# ---------------------------------------------------------------- 48-F7
def test_48_f7_disk_predict_survives_a_non_listed_exception_from_one_model(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """A TypeError from one model is recorded and skipped; the other model's predictions are still returned."""
    from mlframe.training.core import _predict_main_suite as mod

    files = [str(tmp_path / "a.dump"), str(tmp_path / "b.dump")]
    cache = {f: SimpleNamespace(model=SimpleNamespace(name=f)) for f in files}

    def fake_prepare(df, model, *a, **k):
        """Raise a TypeError for model a only."""
        if model.name.endswith("a.dump"):
            raise TypeError("boom")
        return df

    monkeypatch.setattr(mod, "_prepare_suite_model_input", fake_prepare)
    monkeypatch.setattr(mod, "_predict_mlframe_mo_try", lambda *a, **k: np.arange(3))
    monkeypatch.setattr(mod, "is_composite_wrapper", lambda m: False)
    results: dict = {"predictions": {}, "probabilities": {}}
    mod._predict_mlframe_mo_quantile_bundles_skipped_fix(
        {},
        files,
        str(tmp_path),
        False,
        cache,
        None,
        None,
        {},
        results,
        [],
        {},
        None,
        False,
        [],
        {},
        {},
    )
    assert list(results["predictions"]) == ["b"]


# ---------------------------------------------------------------- 48-F8
def test_48_f8_fhc_gets_one_train_aligned_weight_array_not_the_schema_dict() -> None:
    """The FHC step receives the first non-uniform schema's weights sliced to the filtered train rows (None when absent)."""
    from mlframe.training.core._phase_train_one_target_model_setup import _fhc_train_sample_weight

    w = np.arange(10, dtype=float)
    ctx = SimpleNamespace(sample_weights={"uniform": None, "rec": w}, filtered_train_idx=np.array([1, 3, 5]), train_idx=np.arange(5))
    assert np.array_equal(_fhc_train_sample_weight(ctx, 3), np.array([1.0, 3.0, 5.0]))
    ctx.sample_weights = {"uniform": None}
    assert _fhc_train_sample_weight(ctx, 3) is None


# ---------------------------------------------------------------- 49-F1
def test_49_f1_object_target_token_hashes_content_not_pointers() -> None:
    """Equal string labels held in distinct objects share a token; different labels differ."""
    from mlframe.training.feature_handling.apply import _target_content_token

    a = np.array(["".join(["ab", str(i)]) for i in range(20)], dtype=object)
    b = np.array(["".join(["ab", str(i)]) for i in range(20)], dtype=object)
    c = np.array(["".join(["cd", str(i)]) for i in range(20)], dtype=object)
    assert _target_content_token(a) == _target_content_token(b)
    assert _target_content_token(a) != _target_content_token(c)
