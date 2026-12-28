"""Regression tests for the p2-batch-09 audit findings (32-F6..F12 feature selection, 33-F2..F6 inference/metrics, 34-F2..F8 metrics)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold

# ---------------------------------------------------------------- 32-F6 / 32-F7


def test_32_f6_loser_revisit_restores_winner_fi() -> None:
    """A rejected same-N revisit overwrites the winner's FI keys; the rollback must restore the winner's values."""
    from mlframe.feature_selection.wrappers.rfecv._fit_outer_loop import _commit_winning_subset

    winner = {"a": 1.0}
    state = SimpleNamespace(feature_importances={"12_0": winner}, selected_features_per_nfeatures={}, per_fold_scores={})
    keys_before = set(state.feature_importances)
    values_before = dict(state.feature_importances)
    state.feature_importances["12_0"] = {"a": 0.0}  # the loser's run overwrote the key
    state.feature_importances["12_1"] = {"a": 0.5}  # and added a new one
    self_ = SimpleNamespace(keep_loser_subset_fi=False)
    _commit_winning_subset(self_, False, list(range(12)), state, [0.1], keys_before, values_before)
    assert state.feature_importances == {"12_0": winner}


def test_32_f7_empty_fold_fi_key_uses_searched_n() -> None:
    """The empty-fold FI key is built from the searched N passed in, not from a prescreen-masked subset length."""
    from mlframe.feature_selection.wrappers.rfecv._fit_fold import _fold_slice_is_empty

    fi: dict = {}
    scores: list = []
    empty = np.empty((0, 3))
    assert _fold_slice_is_empty(0, 40, empty, np.empty(0), np.ones((2, 3)), np.ones(2), scores, fi) is True
    assert list(fi) == ["40_0"]


# ---------------------------------------------------------------- 32-F8


def test_32_f8_timestamps_popped_when_cv_is_a_splitter() -> None:
    """``timestamps`` must leave ``fit_params`` even when ``cv`` is already a splitter instance."""
    from sklearn.linear_model import LinearRegression

    from mlframe.feature_selection.wrappers.rfecv._cv_setup import _resolve_cv_and_val_cv

    fit_params = {"timestamps": np.arange(30)}
    X = pd.DataFrame(np.zeros((30, 2)), columns=["a", "b"])
    _resolve_cv_and_val_cv(
        cv=KFold(3),
        X=X,
        y=np.zeros(30),
        groups=None,
        estimator=LinearRegression(),
        cv_shuffle=False,
        random_state=0,
        fit_params=fit_params,
        early_stopping_val_nsplits=0,
        early_stopping_rounds=None,
        _polars_time_series_hint=False,
        verbose=0,
    )
    assert "timestamps" not in fit_params


# ---------------------------------------------------------------- 32-F9


def _sanitize(must_include: list, X: pd.DataFrame) -> pd.DataFrame:
    """Run the RFECV sanitise passes on ``X`` with a minimal fake ``self``."""
    from mlframe.feature_selection.wrappers.rfecv._validate import _sanitize_X_inputs

    self_ = SimpleNamespace(
        must_include=must_include,
        must_exclude=None,
        feature_groups=None,
        verbose=0,
        max_nfeatures=None,
        max_runtime_mins=None,
        cv=3,
        drop_id_like_sequences=True,
        leakage_corr_threshold=None,
        leakage_check=False,
    )
    return _sanitize_X_inputs(self_, X, np.zeros(len(X)))


@pytest.mark.parametrize("kind", ["duplicate", "constant", "id_like"])
def test_32_f9_pinned_column_survives_drop_passes(kind: str) -> None:
    """A must_include column that is a duplicate / constant / ID-like must not be dropped by the sanitise passes."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=60)
    b = {"duplicate": a.copy(), "constant": np.ones(60), "id_like": np.arange(60, dtype=float)}[kind]
    X = pd.DataFrame({"a": a, "b": b, "z": rng.normal(size=60)})
    assert "b" in _sanitize(["b"], X).columns
    assert "b" not in _sanitize([], X).columns  # without the pin the same column is dropped (the drop pass is live)


# ---------------------------------------------------------------- 32-F10


class _ColumnRecorder(RegressorMixin, BaseEstimator):
    """Regressor that records the column set of every fit in a class-level list."""

    seen: list = []

    def fit(self, X, y, sample_weight=None):
        """Record the columns and memorise the mean."""
        type(self).seen.append(list(X.columns))
        self.m_ = float(np.mean(y))
        return self

    def predict(self, X):
        """Constant prediction."""
        return np.full(len(X), self.m_)


def test_32_f10_swap_trials_include_pinned_columns() -> None:
    """Every CV fit of the SFFS swap pass must contain the pinned columns, which stay out of the stored subset."""
    from mlframe.feature_selection.wrappers.rfecv._sffs import _sffs_swap_pass

    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(40, 4)), columns=["a", "b", "c", "d"])
    y = rng.normal(size=40)
    self_ = SimpleNamespace(swap_top_k=1, _fit_sample_weight_=None, _fit_groups_=None, mean_perf_weight=1.0, std_perf_weight=0.0, _must_include_resolved=["a"])
    sel = {2: ["b", "c"]}
    _ColumnRecorder.seen = []
    _sffs_swap_pass(
        self_,
        X,
        y,
        _ColumnRecorder(),
        KFold(2),
        "neg_mean_squared_error",
        2,
        -1e9,
        sel,
        {},
        ["b", "c", "d"],
        {2: -1e9},
        {2: 0.0},
        0,
        4,
    )
    assert _ColumnRecorder.seen, "the swap pass evaluated no trial"
    assert all("a" in cols for cols in _ColumnRecorder.seen)
    assert "a" not in sel[2]


# ---------------------------------------------------------------- 32-F11


def test_32_f11_rank_test_keeps_float64_resolution() -> None:
    """Epoch-second-sized features must not collapse into float32 ties in the Mann-Whitney test."""
    from mlframe.feature_selection.wrappers._univariate_ht import _mann_whitney_p_numeric_binary

    x = 1.7e9 + np.arange(200, dtype=np.float64)
    y = (np.arange(200) >= 100).astype(np.int64)
    assert _mann_whitney_p_numeric_binary(x, y) < 1e-30


# ---------------------------------------------------------------- 32-F12


def test_32_f12_stability_votes_are_scale_normalised(monkeypatch: pytest.MonkeyPatch) -> None:
    """With two estimators on different FI scales, the small-scale estimator must still influence the top-K vote."""
    from sklearn.dummy import DummyRegressor

    from mlframe.feature_selection.wrappers.rfecv import _stability_select as mod

    class Big(DummyRegressor):
        """Large-scale importances."""

    class Small(DummyRegressor):
        """Small-scale importances."""

    def fake_fi(model, current_features, *_args, **_kw):
        """Importances by estimator type."""
        if isinstance(model, Big):
            return {"f0": 100.0, "f1": 90.0, "f2": 0.0}
        return {"f0": 0.0, "f1": 0.1, "f2": 0.0}

    monkeypatch.setattr(mod, "get_feature_importances", fake_fi)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 3)), columns=["f0", "f1", "f2"])
    self_ = SimpleNamespace(stability_n_bootstrap=3, verbose=0, _fit_sample_weight_=None, n_repeats=1)
    counts = mod._run_stability_bootstraps(
        self_,
        X,
        rng.normal(size=40),
        rng=np.random.default_rng(0),
        is_df=True,
        n_samples=40,
        n_features=3,
        feature_names=["f0", "f1", "f2"],
        estimators_list=[Big(), Small()],
        importance_getter="auto",
        sub_size=20,
        top_k=1,
    )
    assert counts.tolist() == [0, 3, 0]


# ---------------------------------------------------------------- 33-F2 / 34-F7 / 34-F8 length checks


def test_33_f2_log_loss_and_separation_reject_length_mismatch() -> None:
    """The log-loss and separation kernels must raise on unequal lengths instead of reading out of bounds."""
    from mlframe.metrics._log_loss_and_separation import fast_log_loss_binary, probability_separation_score

    with pytest.raises(ValueError):
        fast_log_loss_binary(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8, 0.5, 0.5]))
    with pytest.raises(ValueError):
        probability_separation_score(np.array([0, 1, 0, 1]), np.array([0.1, 0.9]))


def test_34_f7_deviances_reject_length_mismatch() -> None:
    """Poisson / gamma / general Tweedie deviance must raise on a length mismatch."""
    from mlframe.metrics.regression._regression_deviance import fast_gamma_deviance, fast_poisson_deviance, fast_tweedie_deviance

    y = np.arange(1.0, 11.0)
    for fn in (fast_poisson_deviance, fast_gamma_deviance, lambda a, b: fast_tweedie_deviance(a, b, power=1.5)):
        with pytest.raises(ValueError):
            fn(y, y[:7])


def test_34_f8_fast_rmse_and_rmse_loss_reject_shape_mismatch() -> None:
    """``fast_rmse`` and ``rmse_loss`` must raise on a short or column-shaped prediction."""
    from mlframe.metrics.scoring import fast_rmse, rmse_loss

    y = np.arange(10.0)
    for fn in (fast_rmse, rmse_loss):
        with pytest.raises(ValueError):
            fn(y, y[:-5])
        with pytest.raises(ValueError):
            fn(y, y[:, None])
    assert fast_rmse(y, y) == 0.0


# ---------------------------------------------------------------- 33-F3


def test_33_f3_batch_rmse_integer_inputs_keep_fraction() -> None:
    """Integer targets and predictions must give the float RMSE, not a truncated integer."""
    from mlframe.metrics._gpu_metrics import compute_batch_rmse

    out = compute_batch_rmse(np.array([0, 0, 0, 0]), np.array([1, 2, 1, 2]), force_backend="cpu")
    assert float(np.asarray(out).ravel()[0]) == pytest.approx(np.sqrt(2.5))


# ---------------------------------------------------------------- 33-F4 / 33-F5


def test_33_f4_tree_shap_pipeline_explains_transformed_input() -> None:
    """SHAP values of a Pipeline must be additive to the pipeline's prediction, i.e. computed on the scaled input."""
    lgb = pytest.importorskip("lightgbm")
    pytest.importorskip("shap")
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from mlframe.inference.tree_shap import TreeExplainer

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 3)) * 1000 + 500, columns=["a", "b", "c"])
    y = (X["a"] - 500) / 1000 + 0.5 * (X["b"] - 500) / 1000
    pipe = Pipeline([("scale", StandardScaler()), ("m", lgb.LGBMRegressor(n_estimators=10, verbose=-1))]).fit(X, y)
    ex = TreeExplainer(pipe)
    phi = np.asarray(ex.shap_values(X))
    recon = phi.sum(axis=1) + float(np.asarray(ex.expected_value).ravel()[0])
    np.testing.assert_allclose(recon, pipe.predict(X), atol=1e-3)


class _AddSumColumn(BaseEstimator):
    """Transformer that appends the row sum as a new column (changes the feature count)."""

    def fit(self, X, y=None):
        """No state."""
        return self

    def transform(self, X):
        """Frame with an extra ``s`` column."""
        out = pd.DataFrame(X).copy()
        out["s"] = out.sum(axis=1)
        return out


def test_33_f5_compute_shap_on_cv_pipeline_uses_prefit_steps() -> None:
    """``compute_shap_on_cv`` on a Pipeline must explain the booster on the transformed (4-column) data."""
    lgb = pytest.importorskip("lightgbm")
    pytest.importorskip("shap")
    from imblearn.pipeline import Pipeline

    from mlframe.inference.explainability import compute_shap_on_cv

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    y = pd.Series((X["a"] + X["b"] > 0).astype(int))
    model_class = Pipeline([("add", _AddSumColumn()), ("est", lgb.LGBMClassifier)])
    values, *_ = compute_shap_on_cv(
        X,
        y,
        model_class,
        {"n_estimators": 5, "verbose": -1, "min_child_samples": 2},
        KFold(2),
        show_oos_metrics=False,
        plot=False,
    )
    assert np.asarray(values).shape[-1] == 4


# ---------------------------------------------------------------- 33-F6


def test_33_f6_bootstrap_chunk_is_byte_budgeted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default chunk size must shrink with n so the int64 index matrix stays within the byte budget."""
    from mlframe.metrics import _bootstrap_auc_resample as mod

    sizes: list = []
    real = mod._fused_resample_auc_batch_parallel

    def spy(idxs, *a, **k):
        """Record the index matrix shape, then delegate."""
        sizes.append(idxs.shape)
        return real(idxs, *a, **k)

    monkeypatch.setattr(mod, "_INDEX_CHUNK_BUDGET_BYTES", 8 * 50 * 4)  # room for 4 resamples of n=50
    monkeypatch.setattr(mod, "_fused_resample_auc_batch_parallel", spy)
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 25)
    s = rng.permutation(50).astype(np.float64)
    out = mod.bootstrap_auc_distribution_parallel(y, s, 10, random_state=0)
    assert out is not None and len(out) == 10
    assert max(sh[0] for sh in sizes) == 4


# ---------------------------------------------------------------- 34-F2


def test_34_f2_calibration_report_filters_group_ids_with_nan_probs() -> None:
    """A NaN probability with ``group_ids`` must be dropped from the groups too instead of aborting the report."""
    from mlframe.metrics.classification._classification_report import fast_calibration_report

    rng = np.random.default_rng(0)
    n = 120
    y = rng.integers(0, 2, n)
    p = np.clip(0.5 * y + 0.25 + rng.normal(0, 0.1, n), 0.01, 0.99)
    p[3] = np.nan
    g = np.repeat(np.arange(4), n // 4)
    rep = fast_calibration_report(y_true=y, y_pred=p, group_ids=g, show_plots=False)
    assert np.isfinite(rep.brier_loss) and np.isfinite(rep.ece)
    assert rep.roc_auc > 0.9  # the 119 finite rows still carry the separable signal


# ---------------------------------------------------------------- 34-F3 / 34-F4


def test_34_f3_balanced_accuracy_and_gmean_match_fused_block() -> None:
    """Standalone balanced accuracy / G-mean agree with the fused block on a single-class y_true."""
    from mlframe.metrics.classification._classification_extras import balanced_accuracy_binary, g_mean_binary
    from mlframe.metrics.classification._classification_extras_blocks import fast_binary_confusion_metrics_block

    y = np.ones(8, dtype=np.int64)
    block = fast_binary_confusion_metrics_block(y, y)
    assert balanced_accuracy_binary(y, y) == pytest.approx(block["balanced_accuracy"])
    assert balanced_accuracy_binary(y, y) == pytest.approx(1.0)
    assert g_mean_binary(y, y) == pytest.approx(block["G_mean"])
    assert g_mean_binary(y, y) == pytest.approx(1.0)


def test_34_f4_block_kappa_is_one_for_perfect_single_class() -> None:
    """The fused block's Cohen kappa is 1.0 for perfect agreement on one class, like ``cohen_kappa_binary``."""
    from mlframe.metrics.classification._classification_extras import cohen_kappa_binary
    from mlframe.metrics.classification._classification_extras_blocks import fast_binary_confusion_metrics_block

    y = np.ones(8, dtype=np.int64)
    assert cohen_kappa_binary(y, y) == 1.0
    assert fast_binary_confusion_metrics_block(y, y)["Cohen_kappa"] == 1.0


# ---------------------------------------------------------------- 34-F5 / 34-F6


def test_34_f5_parallel_max_error_propagates_nan() -> None:
    """The parallel max-error kernels return NaN for a NaN residual, like the sequential ones."""
    from mlframe.metrics.regression._regression_metrics import _fast_max_error_par, _fused_regression_pass1_par, _fused_regression_welford_par

    yt = np.arange(1000, dtype=np.float64)
    yp = yt + 1.0
    yp[500] = np.nan
    assert np.isnan(_fast_max_error_par(yt, yp))
    assert np.isnan(_fused_regression_pass1_par(yt, yp, 4)[2])
    assert np.isnan(_fused_regression_welford_par(yt, yp, 4)[2])


def test_34_f6_kendall_tau_nan_input_is_nan() -> None:
    """``fast_kendall_tau`` returns NaN (not a biased finite tau) when a value is NaN, below and above the numba threshold."""
    from mlframe.metrics.regression._regression_corr import fast_kendall_tau

    for n in (300, 600):
        a = np.arange(n, dtype=np.float64)
        b = a.copy()
        b[5] = np.nan
        assert np.isnan(fast_kendall_tau(a, b))
