"""Audit 35-F1: the diversity auto-drop must slice ``gate.gate_preds`` together with the members and tags."""

from __future__ import annotations

import numpy as np

from mlframe.models.ensembling import score as sc
from mlframe.models.ensembling.score_stages import _GateState


def test_gate_preds_realigned_after_diversity_drop(monkeypatch) -> None:
    """After a member is dropped by the diversity step, gate_preds must have as many entries as members."""
    members = [object(), object(), object()]
    preds = [np.zeros(3), np.ones(3), np.full(3, 2.0)]
    gate = _GateState(members, preds, "val", ["a", "b", "c"], ["a", "b", "c"], "e", 0.0, 0.0, 0.0, 0.0, gate_stats={})
    monkeypatch.setattr(sc, "compute_high_correlation_pairs", lambda *a, **k: ([], "val"))
    monkeypatch.setattr(sc, "apply_diversity_drop", lambda **k: (members[:2], ["a", "b"], ["a", "b"], ["c"]))
    monkeypatch.setattr(sc, "filter_sign_sensitive_flavours", lambda **k: list(k["ensembling_methods"]))
    monkeypatch.setattr(sc, "collapse_to_single_flavour_if_identical", lambda **k: k["_gate_preds_for_check"])
    out = sc._apply_diversity_and_flavour_filters(
        gate,
        ["arithm"],
        is_regression=True,
        verbose=False,
        res={},
        diversity_corr_warn_threshold=0.9,
        auto_drop_diversity_above=0.99,
        early_exit_if_identical=False,
    )
    assert len(gate.gate_preds) == len(gate.members) == 2
    assert len(out) == 2
