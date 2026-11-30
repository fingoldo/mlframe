"""Regression tests for the 2026-11-30 training-core batch (40-F1, 40-F2, 48-F1, 48-F2)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd


def test_w1130_40_f1_two_column_oof_probs_use_positive_column() -> None:
    """A (N, 2) predict_proba OOF matrix must tune on the same threshold as its 1-D positive column."""
    from mlframe.training._honest_decision_threshold import decision_threshold_block

    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(int)
    p1 = np.clip(0.3 * y + rng.random(400) * 0.7, 0, 1)
    one_d = decision_threshold_block(None, oof_probs=p1, oof_target=y, n_boot=5)
    two_d = decision_threshold_block(None, oof_probs=np.column_stack([1 - p1, p1]), oof_target=y, n_boot=5)
    assert two_d["status"] == "ok"
    assert two_d["n_oof"] == 400
    assert two_d["tuned"]["threshold"] == one_d["tuned"]["threshold"]
    multi = decision_threshold_block(None, oof_probs=np.full((400, 3), 1 / 3), oof_target=y, n_boot=5)
    assert multi["status"] == "skipped"


def test_w1130_40_f2_dataset_cache_signature_sees_unsampled_cells() -> None:
    """A single edited cell outside the sampled rows must change the LGB and XGB cache keys."""
    from mlframe.training._lgb_shim_helpers import _signature_of as lgb_sig
    from mlframe.training.xgb_shim import _signature_of as xgb_sig

    a = pd.DataFrame({"x": np.arange(1000, dtype=float), "y": np.arange(1000, dtype=float)})
    b = a.copy()
    b.iloc[501, 0] = -5.0
    assert lgb_sig(a) != lgb_sig(b)
    assert xgb_sig(a) != xgb_sig(b)


def test_w1130_48_f1_ctx_sample_weights_resolved_by_schema() -> None:
    """Weights are keyed by schema name; the resolver returns the recency array, not a target-name lookup."""
    from mlframe.training.core._ctx_sample_weight import resolve_ctx_sample_weight

    w = np.array([1.0, 2.0])
    assert resolve_ctx_sample_weight(SimpleNamespace(sample_weights={"uniform": None, "recency": w})) is w
    assert resolve_ctx_sample_weight(SimpleNamespace(sample_weights={"uniform": None})) is None
    assert resolve_ctx_sample_weight(SimpleNamespace(sample_weights=None)) is None


def test_w1130_48_f2_disk_predict_skips_multi_target_suite_ensemble() -> None:
    """Two targets with different class counts must not be averaged into a suite-wide ensemble."""
    from mlframe.training.core._predict_main_suite import _predict_mlframe_mo_len_all_probs

    a = np.full((4, 2), 0.5)
    b = np.full((4, 3), 1 / 3)
    results: dict = {"probabilities": {}, "predictions": {}}
    per_target_probs = {("binary_classification", "t1"): [a], ("multiclass_classification", "t2"): [b]}
    _predict_mlframe_mo_len_all_probs(
        [a, b],
        False,
        results,
        per_target_probs,
        {},
        {},
        {},
        {},
        [],
        [],
        {},
    )
    assert "ensemble_probabilities" not in results
    assert "ensemble_predictions" not in results
