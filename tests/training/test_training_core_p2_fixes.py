"""Regression tests for the p2-batch-12 audit findings (39-F1..F6, 40-F3..F12, 41-F1, 42-F1, 44-F1)."""

import logging
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------- 39-F1 / 39-F2
def test_39_f1_classifier_proba_failure_does_not_stamp_label_preds(monkeypatch):
    """A classifier whose calib predict_proba raised must leave calib_preds None, not hard class labels."""
    from mlframe.training import _calib_oof_outputs as m

    class Clf:
        """Classifier stub with both predict_proba and predict."""

        def predict_proba(self, X):
            """Unused: the patched predict_with_fallback decides."""
            raise AssertionError

        def predict(self, X):
            """Unused: the patched predict_with_fallback decides."""
            raise AssertionError

    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    monkeypatch.setattr(m, "_prepare_test_split", lambda **kw: (frame, pd.Series([0, 1, 0]), None))
    monkeypatch.setattr(m, "_sanitize_frame_columns", lambda d: d)
    monkeypatch.setattr(m, "_apply_row_wise_extensions", lambda d, c: d)
    monkeypatch.setattr(m, "_align_to_model_feature_names", lambda d, mdl: d)

    def fake_predict(model, X, method, **_kwargs):
        """Fail for proba, return labels for predict."""
        if method == "predict_proba":
            raise ValueError("schema mismatch")
        return np.array([0, 1, 0])

    monkeypatch.setattr(m, "_predict_with_fallback", fake_predict)
    out = m.compute_calib_and_oof_outputs(
        model=Clf(),
        calib_df=frame,
        calib_target=[0, 1, 0],
        real_drop_columns=None,
        pre_pipeline=None,
        skip_pre_pipeline_transform=True,
        skip_preprocessing=True,
        fit_params={},
        model_type_name="x",
        model_name="clf",
    )
    assert out[0] is None
    assert out[2] is None


def test_39_f2_missing_columns_warn_and_polars_is_supported(caplog):
    """Missing expected columns are logged at WARNING; a polars frame no longer hits AttributeError on .reindex."""
    from mlframe.training._calib_oof_outputs import _align_to_model_feature_names

    model = SimpleNamespace(feature_names_in_=np.array(["a", "b"]))
    with caplog.at_level(logging.WARNING):
        res = _align_to_model_feature_names(pd.DataFrame({"a": [1.0]}), model)
    assert list(res.columns) == ["a", "b"]
    assert any(r.levelno == logging.WARNING and "absent" in r.getMessage() for r in caplog.records)
    pl = pytest.importorskip("polars")
    res_pl = _align_to_model_feature_names(pl.DataFrame({"b": [1.0], "a": [2.0], "z": [0.0]}), model)
    assert res_pl.columns == ["a", "b"]
    res_pl2 = _align_to_model_feature_names(pl.DataFrame({"a": [2.0]}), model)
    assert res_pl2.columns == ["a", "b"]


# ---------------------------------------------------------------- 39-F3 / F4 / F5
def _patch_pelt(monkeypatch, breakpoints):
    """Make the njit PELT kernel return fixed raw breakpoints."""
    import mlframe.signal._pelt_l2_njit as k

    monkeypatch.setattr(k, "pelt_l2", lambda y, ms, pen: list(breakpoints))


def test_39_f3_single_row_segment_does_not_get_infinite_effect(monkeypatch):
    """A one-row segment next to a noisy one has an in-noise shift: it must be dropped, not promoted to effect=inf."""
    from mlframe.signal.changepoint_detection import detect_regime_changepoints

    rng = np.random.default_rng(0)
    y = rng.normal(0.0, 1.0, 40)
    y[0] = float(np.mean(y[1:])) + 0.05
    _patch_pelt(monkeypatch, [1])
    res = detect_regime_changepoints(y, min_segment_length=1, min_effect_size=1.0)
    assert res["breakpoints"] == []


def test_39_f4_effect_uses_surviving_right_neighbour(monkeypatch):
    """Every kept breakpoint must satisfy the effect gate against the segments that exist in the final output."""
    from mlframe.signal.changepoint_detection import detect_regime_changepoints

    rng = np.random.default_rng(155)
    y = np.concatenate([rng.normal(0, 1, 100), rng.normal(1.5, 1, 10), rng.normal(0, 1, 390)])
    _patch_pelt(monkeypatch, [100, 110])
    res = detect_regime_changepoints(y, min_segment_length=5, min_effect_size=1.0, return_segment_stats=True)
    b = [0, *res["breakpoints"], len(y)]
    for i in range(1, len(b) - 1):
        left, right = y[b[i - 1] : b[i]], y[b[i] : b[i + 1]]
        pooled = np.sqrt((np.var(left, ddof=1) + np.var(right, ddof=1)) / 2.0)
        assert abs(right.mean() - left.mean()) / pooled >= 1.0


def test_39_f5_non_finite_input_raises():
    """NaN / inf in y is rejected up front instead of silently returning one regime."""
    from mlframe.signal.changepoint_detection import detect_regime_changepoints

    y = np.r_[np.zeros(30), np.ones(30)]
    y[10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        detect_regime_changepoints(y)


# ---------------------------------------------------------------- 39-F6
def test_39_f6_stale_takeover_never_removes_a_fresh_lock(tmp_path):
    """The stale-lock removal moves the file atomically and puts a fresh (different) lock back instead of deleting it."""
    from mlframe.system.kernel_tuning_cache import _ensure

    lock = tmp_path / "tune.lock"
    lock.write_text("111:tok", encoding="utf-8")
    assert _ensure._remove_stale_lock(lock, "111:tok") is True
    assert not lock.exists()
    lock.write_text("222:fresh", encoding="utf-8")  # another process created its own lock after we judged the old one stale
    assert _ensure._remove_stale_lock(lock, "111:tok") is False
    assert lock.read_text(encoding="utf-8") == "222:fresh"
    assert [p.name for p in tmp_path.iterdir()] == ["tune.lock"]
    assert _ensure._remove_stale_lock(tmp_path / "missing.lock", "x") is True


# ---------------------------------------------------------------- 40-F3
def test_40_f3_partial_walk_failure_restores_applied_mutations():
    """A walk that raises midway must restore the strips it already applied to the caller's live object."""
    from mlframe.training._io_save import _collect_swaps_guarded

    class Bad:
        """Object whose ``_orig_mod`` access raises a non-AttributeError."""

        @property
        def _orig_mod(self):
            """Raise to abort the walk."""
            raise RuntimeError("boom")

    trainer = object()
    payload = SimpleNamespace()
    payload.__dict__["_trainer"] = trainer
    payload.__dict__["bad"] = Bad()
    swaps, strips = _collect_swaps_guarded(payload)
    assert (swaps, strips) == ([], [])
    assert payload.__dict__["_trainer"] is trainer


# ---------------------------------------------------------------- 40-F4
def test_40_f4_single_class_one_column_is_all_ones():
    """A (N, 1) per-label proba whose only seen class is 1 is a constant-positive label, not an all-zero one."""
    from mlframe.training._classif_helpers import _canonical_predict_proba_shape

    probs = [np.ones((4, 1)), np.ones((4, 1)), np.column_stack([np.full(4, 0.7), np.full(4, 0.3)])]
    out = _canonical_predict_proba_shape(probs, classes_=[np.array([1]), np.array([0]), np.array([0, 1])])
    assert out[:, 0].tolist() == [1.0] * 4
    assert out[:, 1].tolist() == [0.0] * 4
    assert np.allclose(out[:, 2], 0.3)


# ---------------------------------------------------------------- 40-F5
def test_40_f5_decategorise_never_mutates_flagged_caller_frame():
    """A frame carrying the ``_mlframe_filled`` flag is still copied before float categoricals are recast."""
    from mlframe.training._eval_helpers import _decategorise_float_cat_columns

    df = pd.DataFrame({"c": pd.Categorical([0.5, 1.5, 0.5])})
    object.__setattr__(df, "_mlframe_filled", True)
    out, _, _ = _decategorise_float_cat_columns(df)
    assert isinstance(df["c"].dtype, pd.CategoricalDtype)
    assert out["c"].dtype.kind == "f"


# ---------------------------------------------------------------- 40-F6
def test_40_f6_split_without_positives_reads_zero_percent():
    """A val split holding only label 0 shows 0%, not 100%."""
    from mlframe.training._eval_helpers import _append_split_rate_suffix

    name = _append_split_rate_suffix("m BTTR=2% x", split_name="val", target=np.zeros(50))
    assert "BTTR/BTV=2%/0%" in name
    name = _append_split_rate_suffix("m BTTR=2% x", split_name="val", target=np.array([0, 1, 1, 1]))
    assert "BTTR/BTV=2%/75%" in name


# ---------------------------------------------------------------- 40-F7
def test_40_f7_chain_seeds_length_validated():
    """chain_seeds shorter than n_chains fails at config time, not with an IndexError inside fit."""
    from mlframe.training._model_configs_behavior import MultilabelDispatchConfig

    with pytest.raises(ValueError, match="chain_seeds"):
        MultilabelDispatchConfig(strategy="chain", chain_seeds=[1, 2])
    assert MultilabelDispatchConfig(strategy="chain", chain_seeds=[1, 2, 3]).chain_seeds == [1, 2, 3]


# ---------------------------------------------------------------- 40-F8
def test_40_f8_two_label_multilabel_is_calibrated_per_label():
    """A 2-label multilabel entry ((N, 2) probs and (N, 2) target) takes the multi-output calibration path."""
    from mlframe.training._calibration_models import calibrate_namespace_model
    from mlframe.training.configs import TargetTypes

    rng = np.random.default_rng(0)
    cy = rng.integers(0, 2, size=(60, 2))
    cp = np.clip(cy * 0.6 + rng.uniform(0, 0.4, size=(60, 2)), 0, 1)
    base = SimpleNamespace(predict_proba=lambda X: cp)
    entry = SimpleNamespace(model=base, calib_probs=cp, calib_target=cy)
    assert calibrate_namespace_model(entry, target_type=TargetTypes.MULTILABEL_CLASSIFICATION) is True
    assert entry.model is not base


# ---------------------------------------------------------------- 40-F9 / F10
def test_40_f9_setup_failure_restores_net_device_and_mode(monkeypatch):
    """When the CUDA-batched setup block fails, the caller's net is moved back and its train mode restored."""
    torch = pytest.importorskip("torch")
    from mlframe.training import _feature_importances as fi

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    class Net:
        """Stub net: ``.to(cuda)`` moves it and then fails (as an OOM mid-transfer would)."""

        def __init__(self):
            self.training = True
            self.dev = "cpu"

        def parameters(self):
            """Yield one CPU parameter so the original device can be read."""
            yield torch.zeros(1)

        def to(self, device):
            """Record the device; raise when it is cuda."""
            self.dev = str(device)
            if "cuda" in self.dev:
                raise RuntimeError("out of memory")
            return self

        def eval(self):
            """Switch to eval mode."""
            self.training = False

        def train(self, flag=True):
            """Set the training flag."""
            self.training = flag

    net = Net()
    res = fi._cuda_batched_permutation_importance(net, np.zeros((20, 3)), np.zeros(20))
    assert res is None
    assert net.dev == "cpu"
    assert net.training is True


def test_40_f10_net_input_frame_gets_a_subsample_and_first_layer_skips_it(monkeypatch):
    """The net-input transform sees at most the permutation cap of rows, and is not called at all for first_layer."""
    from mlframe.training import _feature_importances as fi

    seen = []
    monkeypatch.setattr(fi, "_torch_module_from_model", lambda m: object())
    monkeypatch.setattr(fi, "_net_input_frame", lambda m, X: seen.append(len(X)) or X)
    monkeypatch.setattr(fi, "_captum_integrated_gradients_importance", lambda net, X, **_kwargs: np.ones(2))
    monkeypatch.setattr(fi, "_first_layer_weight_importance", lambda net: np.ones(2))
    X = pd.DataFrame(np.zeros((fi._PERM_FI_MAX_SAMPLES + 3000, 2)))
    y = np.zeros(len(X))
    fi._non_native_importances(object(), X, y, "captum", None)
    assert seen == [fi._PERM_FI_MAX_SAMPLES]
    seen.clear()
    fi._non_native_importances(object(), X, y, "first_layer", None)
    assert seen == []


# ---------------------------------------------------------------- 40-F11
def test_40_f11_length_mismatch_is_skipped_not_truncated():
    """OOF probs and target of different length cannot be paired by position: the block reports skipped."""
    from mlframe.training._honest_decision_threshold import decision_threshold_block

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 100)
    out = decision_threshold_block(None, oof_probs=rng.uniform(size=90), oof_target=y)
    assert out["status"] == "skipped"
    assert "paired" in out["reason"]


# ---------------------------------------------------------------- 40-F12
def test_40_f12_blend_zone_does_not_touch_third_bucket():
    """With a blend width wider than the left bucket, rows of an earlier bucket keep their own model's prediction."""
    from mlframe.training._direct_horizon_bucket_forecaster import DirectHorizonBucketForecaster

    class Const:
        """Regressor predicting the constant it was fit to (mean of y)."""

        def fit(self, X, y):
            """Memorise the mean."""
            self.c = float(np.mean(y))
            return self

        def predict(self, X):
            """Return the constant for every row."""
            return np.full(len(X), self.c)

    days = np.arange(1, 15)
    y = np.where(days <= 3, 10.0, np.where(days <= 6, 20.0, 30.0))
    X = pd.DataFrame({"f": days.astype(float)})
    f = DirectHorizonBucketForecaster([(1, 3), (5, 6), (7, 14)], Const).fit(X, y, days)
    preds = f.predict(X, days, edge_blend_width=5)
    assert preds[:3].tolist() == [10.0, 10.0, 10.0]


# ---------------------------------------------------------------- 41-F1
def test_41_f1_isotonic_transform_passes_nan_through():
    """NaN in a base prediction no longer kills the whole isotonic predict call."""
    from mlframe.training._regression_calibration import PointRecalibrator

    x = np.linspace(0, 1, 50)
    g = PointRecalibrator("isotonic").fit(x, x**2)
    out = g.transform(np.array([0.5, np.nan, 1.0]))
    assert np.isnan(out[1]) and np.isfinite(out[0]) and np.isfinite(out[2])


# ---------------------------------------------------------------- 42-F1
def test_42_f1_nan_probability_rows_are_dropped():
    """A row with NaN probability does not pollute the top bin or the ECE."""
    from mlframe.training.composite._calibration_binning import top_label_calibration_bins

    proba = np.array([[0.9, 0.1], [0.8, 0.2], [np.nan, np.nan], [0.1, 0.9]])
    y = np.array([0, 0, 1, 1])
    out = top_label_calibration_bins(y, proba, np.array([0, 1]), n_bins=5)
    assert int(out["bin_count"].sum()) == 3
    assert np.isfinite(out["ece"])


# ---------------------------------------------------------------- 44-F1
class _FakeTransform:
    """Unary transform whose fitted-domain check raises."""

    requires_base = False

    def domain_check(self, y, base=None):
        """Accept every row."""
        return np.ones(len(y), dtype=bool)

    def domain_check_fitted(self, y, base, params):
        """Raise like a transform with missing fitted params."""
        raise KeyError("lam")

    def forward(self, y, base=None, params=None):
        """Return y unchanged."""
        return y


class _FakeSpec:
    """Unary spec stub."""

    name = "spec_fake"
    transform_name = "fake"
    fitted_params: dict = {}
    base_column = None
    extra_base_columns = ()


def test_44_f1_incremental_domain_check_fitted_failure_warns(monkeypatch, caplog):
    """A failing domain_check_fitted is logged at WARNING and the spec is scored NaN instead of on a wider row set."""
    from mlframe.training.composite.discovery import _incremental
    from mlframe.training.configs import CompositeTargetDiscoveryConfig

    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"f0": rng.normal(size=n), "f1": rng.normal(size=n), "y": rng.normal(size=n)})
    monkeypatch.setattr(_incremental, "get_transform", lambda name: _FakeTransform())
    with caplog.at_level(logging.WARNING):
        gain = _incremental._rescore_spec_gain(_FakeSpec(), df, "y", ["f0", "f1", "y"], np.arange(n), CompositeTargetDiscoveryConfig())
    assert np.isnan(gain)
    assert any(r.levelno == logging.WARNING and "domain_check_fitted" in r.getMessage() for r in caplog.records)


def test_44_f1_honest_holdout_domain_check_fitted_failure_skips_spec(monkeypatch, caplog):
    """The honest-holdout rescore warns and leaves the spec's honest gain unset when domain_check_fitted raises."""
    from mlframe.training.composite.discovery import _honest_holdout as h

    monkeypatch.setattr(h, "get_transform", lambda name: _FakeTransform())
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"f0": rng.normal(size=n)})
    spec = _FakeSpec()
    with caplog.at_level(logging.WARNING):
        h._rescore_one_spec(
            spec,
            df=df,
            holdout_idx=np.arange(n),
            y_holdout=rng.normal(size=n),
            x_remaining_for=lambda b: rng.normal(size=(n, 2)),
            prebinned_for=lambda b: None,
            estimator="bin",
            nbins=5,
            aggregation="mean",
            n_neighbors=3,
            random_state=0,
            mi_y_memo={},
            mi_y_memo_lock=threading.Lock(),
        )
    assert not hasattr(spec, "honest_holdout_gain")
    assert any(r.levelno == logging.WARNING and "domain_check_fitted" in r.getMessage() for r in caplog.records)
