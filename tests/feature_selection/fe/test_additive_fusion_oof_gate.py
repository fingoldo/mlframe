"""The out-of-fold check (on by default) of the additive fusion: a fused sum is kept only when a ridge plus a nearest-neighbour regression do not predict worse from it than from
its two halves as separate columns."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters import _fe_additive_fusion as fusion


def test_on_by_default(monkeypatch):
    """The gate is on unless switched off."""
    monkeypatch.delenv("MLFRAME_FE_FUSION_OOF_GATE", raising=False)
    assert fusion.fusion_oof_gate_enabled()
    monkeypatch.setenv("MLFRAME_FE_FUSION_OOF_GATE", "0")
    assert not fusion.fusion_oof_gate_enabled()


def test_badly_weighted_sum_is_refused_and_exact_sum_kept():
    """y = 3 h_a + h_b: an equal-weight fused sum loses to the halves out of fold and is refused; the sum with the target's own weights is not worse and is kept."""
    rng = np.random.default_rng(0)
    n = 4000
    ha, hb = rng.normal(size=n), rng.normal(size=n)
    y = 3.0 * ha + hb + 0.05 * rng.normal(size=n)
    assert not fusion._fusion_keeps(ha + hb, ha, hb, y, seed=0)
    assert fusion._fusion_keeps(3.0 * ha + hb, ha, hb, y, seed=0)


def test_columns_of_another_row_set_are_not_checked():
    """A fused column of a different length than the target (a subsample decision) is kept without a check."""
    rng = np.random.default_rng(1)
    assert fusion._fusion_keeps(rng.normal(size=100), rng.normal(size=100), rng.normal(size=100), rng.normal(size=200), seed=0)
