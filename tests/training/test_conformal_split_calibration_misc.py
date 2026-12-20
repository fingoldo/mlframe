"""Grouped conformal carve, SHAP patch restore, GPU probe failure count, baselines, recalibration, conformal edge cases."""

import inspect

import numpy as np
import pytest

from mlframe.training._conformal_split import carve_calib_conformal_grouped


def test_grouped_carve_partitions_by_whole_groups():
    """Every group lands wholly in one of fit/calib/conformal and the three parts cover train_idx."""
    groups = np.repeat(np.arange(20), 5)
    idx = np.arange(100)
    fit, cal, conf = carve_calib_conformal_grouped(idx, 0.2, 0.2, group_values=groups, seed=1)
    assert fit.size and cal.size and conf.size
    assert np.array_equal(np.sort(np.concatenate([fit, cal, conf])), idx)
    assert not set(groups[fit]) & set(groups[cal])
    assert not set(groups[fit]) & set(groups[conf])
    assert not set(groups[cal]) & set(groups[conf])


def test_shap_transformer_patch_is_restored():
    """The is_transformers_lm patch is undone after the block."""
    pytest.importorskip("shap")
    import shap.utils.transformers as tf

    from mlframe.training._confidence_analysis import _shap_transformer_detection_disabled

    original = tf.is_transformers_lm
    with _shap_transformer_detection_disabled(True):
        assert tf.is_transformers_lm(object()) is False
    assert tf.is_transformers_lm is original


def test_gpu_probe_survives_single_failure(monkeypatch):
    """One probe failure does not disable the backend; three in a row do."""
    from mlframe.training import _gpu_state_probe as gp

    def boom():
        """Fail like a timed-out probe."""
        raise RuntimeError("timeout")

    monkeypatch.setattr(gp, "_BACKEND", "smi")
    monkeypatch.setattr(gp, "_CONSECUTIVE_FAILURES", 0)
    monkeypatch.setattr(gp, "_probe_smi", boom)
    assert gp.gpu_snapshot() is None
    assert gp._BACKEND == "smi"
    gp.gpu_snapshot()
    gp.gpu_snapshot()
    assert gp._BACKEND == "none"


def test_quantile_baseline_labels_do_not_collide():
    """Alphas 0.0001 and 0.0004 keep two distinct prediction labels."""
    from mlframe.training.baselines._dummy_baseline_quantile import _compute_quantile_baselines

    y = np.arange(100.0)
    val, _, _ = _compute_quantile_baselines("t", y, y, y, [0.0001, 0.0004], None)
    labels = [k for k in val if k.startswith("quantile_alpha_")]
    assert len(labels) == 2


def test_bootstrap_logloss_eps_matches_point_estimate():
    """The bootstrap-sample clip equals the point-estimate clip (1e-15)."""
    from mlframe.training.baselines import _dummy_bootstrap as db

    assert inspect.signature(db._vectorized_bootstrap_logloss_samples).parameters["eps"].default == db._LOGLOSS_EPS == 1e-15


def test_cv2_recalibration_gain_uses_interleaved_halves():
    """A drifting, time-ordered slice with a perfect model has ~zero gain (no regime-difference artefact)."""
    from mlframe.training._regression_calibration import cv2_recalibration_gain

    t = np.linspace(0, 10, 400)
    y = 3.0 * t
    assert abs(cv2_recalibration_gain(y.copy(), y, "linear")) < 1e-6


def test_mask_key_distinguishes_masks():
    """Different masks with the same count get different memo keys; equal masks the same."""
    from mlframe.training.composite.discovery._eval import _mask_key

    a = np.array([True, False, True, False])
    b = np.array([False, True, False, True])
    assert _mask_key(a) != _mask_key(b)
    assert _mask_key(a) == _mask_key(a.copy())


def test_conformal_split_accepts_numpy_bool():
    """np.False_ means a random split and np.True_ a time-ordered one, not a 1-entry key."""
    from mlframe.training.composite.conformal import _conformal_internal_split

    fit, cal = _conformal_internal_split(10, np.False_, random_state=0)
    assert fit.size + cal.size == 10
    fit_t, _ = _conformal_internal_split(10, np.True_)
    assert fit_t.tolist() == [0, 1, 2, 3, 4]


def test_conformal_unsplittable_calibration_uses_absolute_score():
    """With 3 calibration rows the radius is the absolute-residual quantile, not an in-sample normalised one."""
    from mlframe.training.composite.conformal import calibrate_conformal

    class _Stub:
        """Minimal fitted estimator."""

        estimator_ = object()

        def predict(self, X):
            """Predict zeros."""
            return np.zeros(len(X))

    stub = _Stub()
    calibrate_conformal(stub, np.zeros((3, 1)), np.array([1.0, 2.0, 3.0]), alpha=0.5, score="normalized")
    assert stub._conformal_q_[0.5] == pytest.approx(2.0)
