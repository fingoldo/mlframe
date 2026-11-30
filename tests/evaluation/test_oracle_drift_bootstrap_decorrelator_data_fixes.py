"""Regression tests for the 2026-11-30 audit batch p2-batch-02 (findings 02-F3..F9 and 03-F4..F16)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest


def test_miller_madow_is_below_plugin_and_non_negative() -> None:
    """02-F3: the Miller-Madow correction is subtracted (plug-in MI is biased up), clamped at 0."""
    from mlframe.data.datasets import _oracle

    rng = np.random.default_rng(0)
    column = rng.normal(size=200)
    labels = rng.integers(0, 2, size=200)
    plugin = _oracle._plugin_mi(column, labels, 10)
    mm = _oracle._miller_madow(column, labels, 10)
    assert mm < plugin or plugin == 0.0
    assert mm >= 0.0
    assert math.isclose(plugin - mm, min(plugin, 9 / 400), rel_tol=1e-9, abs_tol=1e-12)


def test_to_numpy_keeps_masked_categorical_cells_nan() -> None:
    """02-F4: a categorical code of -1 (masked cell) becomes NaN, not -1.0."""
    from mlframe.data.datasets.frames import to_numpy

    frame = pd.DataFrame({"c": pd.Categorical(["a", None, "b", "a"])})
    matrix, _, _ = to_numpy(frame)
    assert np.isnan(matrix[1, 0])
    assert matrix[0, 0] == 0.0 and matrix[2, 0] == 1.0


def test_rounded_interaction_merges_negative_zero() -> None:
    """02-F5: -0.001 and 0.001 round to the same level, not '-0.00|a' vs '0.00|a'."""
    from mlframe.competition.rounded_categorical_interaction import RoundedNumericCategoricalInteraction

    out = RoundedNumericCategoricalInteraction(decimals=2).transform(np.array([-0.001, 0.001]), np.array(["a", "a"]))
    assert out.nunique() == 1


def test_value_uniqueness_docstring_states_train_label_caveat() -> None:
    """02-F6: the encoder's docstring states the train-flag label caveat instead of a blanket no-leakage promise."""
    from mlframe.competition.value_uniqueness_encoder import value_uniqueness_encoder

    doc = value_uniqueness_encoder.__doc__ or ""
    assert "Train-label caveat" in doc and "per fold" in doc


def test_generate_raises_on_unknown_target_name() -> None:
    """02-F7: an unknown target_name raises instead of silently using the first target."""
    from mlframe.data.datasets.generator import generate
    from mlframe.data.datasets.scenarios._reference import friedman1_spec

    spec = friedman1_spec(n_samples=50)
    with pytest.raises(ValueError, match="no target named"):
        generate(spec, target_name="y_typo")


def test_heteroscedasticity_is_deterministic_marginal_probability() -> None:
    """02-F8: the noise is integrated out: no rng dependence, and sigmoid(out) ~ E[sigmoid(s + sd*eps)]."""
    from mlframe.data.datasets._links import apply_heteroscedasticity

    score = np.array([-1.0, 0.0, 2.0])
    columns = {"v": np.full(3, 1.0)}
    out_a, _ = apply_heteroscedasticity(score, {"v": 2.0}, columns, np.random.default_rng(1))
    out_b, _ = apply_heteroscedasticity(score, {"v": 2.0}, columns, np.random.default_rng(2))
    np.testing.assert_array_equal(out_a, out_b)
    sd = math.exp(1.0)
    eps = np.random.default_rng(3).normal(size=200_000)
    mc = np.array([np.mean(1 / (1 + np.exp(-(s + sd * eps)))) for s in score])
    np.testing.assert_allclose(1 / (1 + np.exp(-out_a)), mc, atol=0.03)


def test_friedman2_and_3_docs_state_they_are_approximations() -> None:
    """02-F9: the module and bed docstrings no longer claim an exact reproduction of Friedman-2/3."""
    from mlframe.data.datasets.scenarios import _reference

    assert "APPROXIMATIONS" in (_reference.__doc__ or "")
    assert "APPROXIMATION" in (_reference.friedman2_spec.__doc__ or "")
    assert "APPROXIMATION" in (_reference.friedman3_spec.__doc__ or "")


def test_subpopulation_drift_nan_on_object_column_not_flagged() -> None:
    """03-F4: equal NaN share on an object column gives prevalence 0.2 on both sides, not 0.0 / inf / flagged."""
    from mlframe.evaluation.subpopulation_drift import subpopulation_ratio_drift_check

    train = pd.DataFrame({"g": ["x", "y", None, "x", "x"]})
    test = pd.DataFrame({"g": ["x", "x", "x", None, "y"]})
    report = subpopulation_ratio_drift_check(train, test, "g", dropna=False)
    nan_row = report[report["subgroup_value"].isna()].iloc[0]
    assert nan_row["train_prevalence"] == pytest.approx(0.2)
    assert nan_row["test_prevalence"] == pytest.approx(0.2)
    assert not bool(nan_row["flagged"])


def test_bca_acceleration_rescaled_for_subsampled_jackknife() -> None:
    """03-F5: a jackknife sub-sample of m of n points yields the same CI as the (replicated) full one."""
    from mlframe.evaluation._bootstrap_jackknife import _ci_from_samples

    rng = np.random.default_rng(0)
    samples = rng.exponential(size=500)
    jk_sub = rng.exponential(size=50)
    full_like = np.tile(jk_sub, 10)  # 500 points with the same empirical distribution
    point = float(np.median(samples))
    ref = _ci_from_samples(samples, point, 0.1, "bca", full_like)
    got = _ci_from_samples(samples, point, 0.1, "bca", jk_sub, n_total=500)
    unscaled = _ci_from_samples(samples, point, 0.1, "bca", jk_sub)
    assert got == pytest.approx(ref, rel=1e-6)
    assert unscaled != pytest.approx(ref, rel=1e-6)


def test_staged_early_stopping_snapshots_once_and_truncates() -> None:
    """03-F6: the staged backend deep-copies the ensemble once (not per improving stage) and truncates to the best stage."""
    import copy

    from sklearn.datasets import make_regression
    from sklearn.ensemble import GradientBoostingRegressor

    from mlframe.estimators import early_stopping as es

    X, y = make_regression(n_samples=200, n_features=5, noise=5.0, random_state=0)
    calls = {"n": 0}
    real = copy.deepcopy

    def counting(obj, *args, **kwargs):  # type: ignore[no-untyped-def]
        """Count deep copies of boosting estimators."""
        if isinstance(obj, GradientBoostingRegressor):
            calls["n"] += 1
        return real(obj, *args, **kwargs)

    scoring = lambda yt, yp: -float(np.mean((np.asarray(yt) - np.asarray(yp)) ** 2))
    copy.deepcopy = counting  # type: ignore[assignment]
    try:
        wrapper = es.EarlyStoppingWrapper(
            GradientBoostingRegressor(random_state=0), max_iter=60, patience=60, monotonic_decline_patience=None, scoring=scoring, random_state=0
        )
        wrapper.fit(X, y)
    finally:
        copy.deepcopy = real  # type: ignore[assignment]
    assert calls["n"] <= 3  # clone/other copies are tolerated; per-stage snapshots (dozens) are not
    assert wrapper.best_model_ is not None
    assert len(wrapper.best_model_.estimators_) <= 60


def test_decorrelator_greedy_chain_keeps_third_column() -> None:
    """03-F7: in a chain A~B~C only B is dropped; C is not correlated with the kept A."""
    from mlframe.estimators.custom import MyDecorrelator

    rng = np.random.default_rng(0)
    a = rng.normal(size=20_000)
    b = a + 0.5 * rng.normal(size=20_000)
    c = b + 0.5 * rng.normal(size=20_000)
    X = pd.DataFrame({"a": a, "b": b, "c": c})
    corr = X.corr().abs().to_numpy()
    thr = 0.5 * (corr[0, 2] + min(corr[0, 1], corr[1, 2]))
    assert corr[0, 1] > thr and corr[1, 2] > thr and corr[0, 2] < thr
    dec = MyDecorrelator(threshold=thr).fit(X)
    assert dec.correlated_features_ == {1}


def test_soft_winsor_keeps_fractions_on_integer_input() -> None:
    """03-F8: soft winsorization of an integer array does not truncate the squeezed values to integers."""
    from mlframe.estimators.custom import clip_to_quantiles

    out = clip_to_quantiles(np.arange(1, 101), quantile=0.05, method="winsor_quantile", winsor_rel_muliplier=0.1)
    assert len(np.unique(out[:5])) == 5


def test_get_predicted_classes_out_of_range_picks_nearest() -> None:
    """03-F9: predictions far outside the threshold range map to the NEAREST threshold's class."""
    from mlframe.evaluation.reports import get_predicted_classes

    probs, preds = get_predicted_classes(np.array([3.0, -2.0]))
    assert [int(p) for p in preds] == [3, 0]
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)


def test_binary_preds_follow_pos_label_zero() -> None:
    """03-F10: with pos_label=0 a high P(0) predicts class 0, not 1."""
    from mlframe.evaluation.reports import _evaluate_estimator_nclasses

    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert _evaluate_estimator_nclasses(2, 0.5, probs, 0).tolist() == [0, 1]
    assert _evaluate_estimator_nclasses(2, 0.5, probs, 1).tolist() == [0, 1]
    assert _evaluate_estimator_nclasses(2, 0.5, probs[::-1], 0).tolist() == [1, 0]


def test_target_names_filtered_on_key_not_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """03-F11: target_names={0:'neg',1:'pos'} reaches the classification report instead of being emptied."""
    from sklearn.linear_model import LogisticRegression

    from mlframe.evaluation import reports

    seen: dict = {}

    def spy(show, y_test_test, preds, nclasses, tn, *args, **kwargs):  # type: ignore[no-untyped-def]
        """Capture the ordered target-name list."""
        seen["tn"] = tn
        raise RuntimeError("stop after capture")

    monkeypatch.setattr(reports, "_evaluate_estimator_show_classification_report", spy)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])
    y = pd.Series((X["a"] > 0).astype(int))
    est = LogisticRegression().fit(X, y)
    with pytest.raises(RuntimeError, match="stop after capture"):
        reports.evaluate_estimators(X, X, y, y, estimators=[est], target_names={0: "neg", 1: "pos"}, plot=False)
    assert seen["tn"] == ["neg", "pos"]


def test_banzhaf_mask_block_respects_peak_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """03-F12: the mask block is sized for the ~17 bytes/cell peak, not 1 byte/cell."""
    from mlframe.data_valuation import _mc_sampling as mc

    monkeypatch.setattr(mc, "_MASK_BLOCK_BYTES", 17 * 40 * 3)
    shapes: list = []

    class Spy:
        """Generator wrapper recording the mask-draw shapes."""

        def __init__(self) -> None:
            """Wrap a seeded generator."""
            self.g = np.random.default_rng(0)

        def random(self, shape):  # type: ignore[no-untyped-def]
            """Record and forward the draw."""
            shapes.append(shape)
            return self.g.random(shape)

    mc.data_banzhaf(lambda idx: float(len(idx)), 40, n_coalitions=12, rng=Spy())  # type: ignore[arg-type]
    assert max(s[0] for s in shapes) == 3


def test_resolve_stratify_respects_shuffle_false() -> None:
    """03-F13: shuffle=False returns no stratify vector."""
    from mlframe.estimators.base import EstimatorWithEarlyStopping

    obj = EstimatorWithEarlyStopping.__new__(EstimatorWithEarlyStopping)
    obj.shuffle = False
    assert obj._resolve_stratify(np.array([0, 1] * 10)) is None


def test_fused_bundle_degraded_rule_and_stratify_validation() -> None:
    """03-F14/F15: the fused path reports ``degraded`` like bootstrap_metrics; a short stratify raises ValueError."""
    from mlframe.evaluation._bootstrap_fused_binary_bundle import _validated_stratify, bootstrap_auc_brier_ll_ece_batch
    from mlframe.evaluation._bootstrap_jackknife import _apply_degraded_rule

    lo, hi, degraded = _apply_degraded_rule(np.array([0.2, 0.9]), 6, 10, 0.5, 0.6)
    assert degraded and (lo, hi) == (0.2, 0.9)
    assert _apply_degraded_rule(np.array([0.2, 0.9]), 1, 10, 0.5, 0.6) == (0.5, 0.6, False)
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=60)
    p = rng.random(60)
    out = bootstrap_auc_brier_ll_ece_batch(y, p, n_bootstrap=20, random_state=0)
    assert out is not None and "degraded" in out["brier"]
    with pytest.raises(ValueError, match="stratify length"):
        bootstrap_auc_brier_ll_ece_batch(y, p, n_bootstrap=20, stratify=y[:-5], random_state=0)
    validated = _validated_stratify([0, 1, 0], 3)
    assert validated is not None and validated.shape == (3,)


def test_energy_distance_matches_broadcast_and_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """03-F16: the chunked cdist mean distance equals the (n, m, d) broadcast value without building it."""
    import importlib

    dm = importlib.import_module("mlframe.evaluation.distribution_matching_subset_search")

    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(30, 4)), rng.normal(size=(25, 4))
    ref = float(np.mean(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))
    assert dm._mean_pairwise_distance(a, b) == pytest.approx(ref)
    monkeypatch.setattr(dm, "_PAIRWISE_CHUNK_ELEMENTS", 50)
    assert dm._mean_pairwise_distance(a, b) == pytest.approx(ref)
    ctx = dm._build_joint_ctx(pd.DataFrame(b, columns=list("wxyz")), list("wxyz"))
    assert ctx["target_target_dist"] > 0.0
    monkeypatch.setattr(dm, "_ENERGY_DISTANCE_WARN_ELEMENTS", 100)
    with pytest.warns(UserWarning):
        dm._energy_distance(a, b, 0.0)
