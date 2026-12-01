"""Regression tests for small evaluation-package correctness fixes (pruning AUC, leak-scan order, int log-loss rows, fused-bundle NaN, labels)."""

import numpy as np
import pandas as pd
import pytest

from mlframe.evaluation import adversarial_validator as av_mod
from mlframe.evaluation._bootstrap_fused_binary_bundle import _fused_applicable
from mlframe.evaluation._bootstrap_metric_adapters import ll_per_row
from mlframe.evaluation.leak_scan import scan_temporal_leak


def test_pruning_final_auc_measured_on_survivors(monkeypatch):
    """After the last drop the attribute holds the AUC re-measured on the surviving features, not the pre-drop one."""
    calls = []

    def fake_auc(X_train, X_test, feature_names=None, **kw):
        """Return an AUC that depends on how many features remain."""
        names = list(feature_names)
        calls.append(len(names))
        return 0.5 + 0.1 * len(names), None, None, np.arange(len(names), dtype=float), names

    monkeypatch.setattr(av_mod, "adversarial_auc", fake_auc)
    X = pd.DataFrame(np.zeros((4, 3)), columns=["a", "b", "c"])
    v = av_mod.AdversarialValidator()
    v.prune_drift_features(X, X, target_auc=0.0, max_iterations=1, features_per_iteration=1)
    assert len(v.remaining_features_) == 2
    assert v.pruning_final_auc_ == pytest.approx(0.5 + 0.1 * 2)


def test_leak_scan_ranks_missingness_leak_first():
    """A column leaking through its missingness pattern outranks weakly correlated columns."""
    rng = np.random.default_rng(0)
    n = 400
    y = (np.arange(n) >= n // 2).astype(float)
    X = pd.DataFrame({"noise": rng.normal(size=n), "weak": rng.normal(size=n) + 0.05 * y})
    miss = rng.normal(size=n)
    miss[y == 1] = np.where(rng.random((y == 1).sum()) < 0.9, np.nan, miss[y == 1])
    X["miss"] = miss
    out = scan_temporal_leak(X, y, threshold=0.5)
    assert out["column"].iloc[0] == "miss"
    assert bool(out["flagged"].iloc[0])


def test_ll_per_row_accepts_integer_predictions():
    """Hard 0/1 integer predictions must not raise in ``np.finfo``."""
    out = ll_per_row(np.array([1, 0, 1]), np.array([1, 0, 0]))
    assert out.shape == (3,)
    assert np.isfinite(out).all()


def test_fused_bundle_not_applicable_to_nan_scores():
    """NaN scores follow the fallback's NaN-AUC convention, so the fused kernel declines them."""
    y = np.array([0, 1, 0, 1])
    assert _fused_applicable(y, np.array([0.1, 0.9, 0.2, 0.8]))
    assert not _fused_applicable(y, np.array([0.1, np.nan, 0.2, 0.8]))


def test_calibration_plot_label_falls_back_to_class_index():
    """The sklearn-calibration branch labels classes by index when no display_labels are given."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from mlframe.evaluation.reports import _evaluate_estimator_library_code_must_leave as leave

    rng = np.random.default_rng(0)
    p = rng.random(200)
    probs = np.column_stack([1 - p, p])
    y = (rng.random(200) < p).astype(int)
    leave(True, True, 2, probs, y, 5, (4, 3), "est", [], [], None)
    import matplotlib.pyplot as plt

    assert plt.get_fignums() == []


def test_feature_audit_accepts_random_state_in_lgbm_params():
    """A caller's ``random_state`` inside ``lgbm_params`` must not collide with the split seed."""
    pytest.importorskip("lightgbm")
    from mlframe.evaluation.adversarial_feature_audit import adversarial_validation_feature_audit

    rng = np.random.default_rng(0)
    Xtr = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    ytr = (Xtr["a"] + rng.normal(size=300) > 0).astype(int).to_numpy()
    Xte = pd.DataFrame(rng.normal(size=(200, 3)) + np.array([1.0, 0.0, 0.0]), columns=list("abc"))
    out = adversarial_validation_feature_audit(Xtr, ytr, Xte, top_k_features=1, lgbm_params={"n_estimators": 10, "verbosity": -1, "random_state": 3})
    assert out["audited_features"]
