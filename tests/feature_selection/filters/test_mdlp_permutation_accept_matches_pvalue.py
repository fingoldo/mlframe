"""A permutation-branch MDLP acceptance is always consistent with its reported p-value."""

import numpy as np

from mlframe.feature_selection.filters import _mdlp_validated_split as m


def test_boundary_gain_with_p_equal_alpha_is_rejected(monkeypatch):
    """Four of 99 null draws at or above the gain gives p = 0.05 = alpha; the split must not be accepted."""
    n_perm = 99
    null = np.linspace(0.0, 0.98, n_perm)
    monkeypatch.setattr(m, "_permutation_prefilter_reject", lambda *a, **k: False)
    monkeypatch.setattr(m, "_permutation_null_gain_njit", lambda *a, **k: null.copy())
    gain = float(null[95])
    accept, p, mode = m._split_significant(gain, 1000, 2, np.zeros(3), np.zeros(3, dtype=np.int64), 5, 0.05, n_perm, 0, 1, True)
    assert mode == "permutation"
    assert p == 0.05
    assert not accept


def test_clearly_significant_gain_is_accepted(monkeypatch):
    """A gain above every null draw is accepted with a small p-value."""
    null = np.linspace(0.0, 0.5, 99)
    monkeypatch.setattr(m, "_permutation_prefilter_reject", lambda *a, **k: False)
    monkeypatch.setattr(m, "_permutation_null_gain_njit", lambda *a, **k: null.copy())
    accept, p, _ = m._split_significant(1.0, 1000, 2, np.zeros(3), np.zeros(3, dtype=np.int64), 5, 0.05, 99, 0, 1, True)
    assert accept
    assert p < 0.05
