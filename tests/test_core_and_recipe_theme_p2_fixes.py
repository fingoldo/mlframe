"""Regression tests for the p2-themes batch (A-F1, B-F2, B-F3, B-F4, B-F6)."""

import inspect

import numpy as np

from mlframe.calibration.threshold_optimizer import apply_decision_threshold
from mlframe.feature_engineering.grouped_rank import per_group_rank
from mlframe.feature_selection.filters import permutation as perm
from mlframe.feature_selection.wrappers import select_features_noise_floor
from mlframe.feature_selection.wrappers._knockoffs import _knockoffs_and_swap_seed


def test_apply_threshold_nan_group_uses_fallback() -> None:
    """A-F1: rows of a NaN group get the fallback threshold, never uninitialised memory."""
    out = apply_decision_threshold(np.array([0.9, 0.9, 0.1, 0.1]), 0.5, groups=np.array([1.0, np.nan, 1.0, np.nan]), group_thresholds={1.0: 0.5})
    assert out.tolist() == [1, 1, 0, 0]


def test_knockoff_real_slot_nan_not_constant_marker() -> None:
    """B-F2: NaN entries of the real slot are random draws, not the exact column mean."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    X[:40, 0] = np.nan
    X_real, X_tilde, _ = _knockoffs_and_swap_seed(X, 1)
    assert not np.isnan(X_real).any()
    assert np.unique(X_real[:40, 0]).size > 1
    assert np.isfinite(X_tilde).all()


def test_noise_floor_default_reranks() -> None:
    """B-F3: the default null re-ranks features under permuted y."""
    assert inspect.signature(select_features_noise_floor).parameters["rerank"].default == "permutation"


def test_per_group_rank_null_groups_single_group() -> None:
    """B-F4: float NaN ids form one group; None in object ids does not crash."""
    v = np.array([1.0, 2.0, 5.0, 6.0, 1.0, 2.0])
    out = per_group_rank(v, np.array([0, 0, np.nan, np.nan, 1, 1]), pct=True)
    assert out.tolist() == [0.5, 1.0, 0.5, 1.0, 0.5, 1.0]
    out2 = per_group_rank(v, np.array(["a", "a", None, None, "b", "b"], dtype=object), pct=True)
    assert out2.tolist() == [0.5, 1.0, 0.5, 1.0, 0.5, 1.0]


def test_bc_null_stop_confidence_uses_checked(monkeypatch) -> None:
    """B-F6: a BC clearly-null early stop reports confidence from the checked count, not the full budget."""
    monkeypatch.setattr(perm, "parallel_mi_besag_clifford", lambda **kw: (4, 30))
    n = perm.NMAX_NONPARALLEL_ITERS + 500
    conf, _ = perm._permutation_test_mi(0.1, n, 1000, 0.99, "bc", None, None, None, np.zeros(1), None, 1, np.int32, False, 0.0)
    assert abs(conf - (1.0 - 5.0 / 31.0)) < 1e-9
