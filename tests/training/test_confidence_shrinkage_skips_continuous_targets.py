"""Regression confidence shrinkage must leave continuous-target models alone.

``compute_oof_confidence`` is ``mean(oof | label==1) / mean(oof | label==0)``: a continuous target has no ``label==1`` rows, scores the neutral 1.0, and
``apply_confidence_shrinkage`` then collapsed every test/val prediction onto 0.5 (the chronological-order e2e saw a constant 0.5 regressor).
"""

import numpy as np

from mlframe.training.core._phase_finalize_calibration import _compute_entry_confidences


def test_continuous_target_is_not_shrunk():
    """A continuous target with a NaN warm-up block yields no confidence, so the entry is left unshrunk."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    oof = y + rng.normal(scale=0.3, size=200)
    oof[:40] = np.nan  # warm-up block of a time-ordered OOF
    confidences, preds = _compute_entry_confidences({"k": (object(), oof, y, rng.normal(size=50))}, None)
    assert confidences == {} and preds == {}


def test_binary_target_still_gets_a_confidence():
    """A {0, 1} target keeps the OOF confidence ratio and stays eligible for shrinkage."""
    rng = np.random.default_rng(1)
    y = (rng.random(200) < 0.4).astype(np.float64)
    oof = np.clip(0.3 + 0.4 * y + rng.normal(scale=0.1, size=200), 0.01, 0.99)
    confidences, preds = _compute_entry_confidences({"k": (object(), oof, y, rng.random(50))}, None)
    assert confidences["k"] > 1.0 and "k" in preds
