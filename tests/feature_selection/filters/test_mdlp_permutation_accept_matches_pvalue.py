"""A permutation-branch MDLP verdict is the quantile rule of the production route: accept when the gain exceeds the ``(1 - alpha)`` quantile of the sorted null.

The add-one p-value is reported next to the verdict but is not a second gate (see ``_mdlp_weighted_groups._split_weighted_node``): for 100 permutations it cannot
fall below a depth-decayed alpha, so requiring it would forbid every permutation-branch split from depth 3 on.
"""

import math

import numpy as np

from mlframe.feature_selection.filters import _mdlp_validated_split as m


def _verdict(monkeypatch, null, gain, alpha=0.05):
    """``_split_significant`` on a fixed null with the prefilter off."""
    monkeypatch.setattr(m, "_permutation_prefilter_reject", lambda *a, **k: False)
    monkeypatch.setattr(m, "_permutation_null_gain_njit", lambda *a, **k: null.copy())
    return m._split_significant(gain, 1000, 2, np.zeros(3), np.zeros(3, dtype=np.int64), 5, alpha, null.size, 0, 1, True)


def test_a_gain_equal_to_the_null_quantile_is_rejected(monkeypatch):
    """The bar is strict: a gain tied with the ``(1 - alpha)`` quantile of the null is not a split."""
    n_perm = 99
    null = np.linspace(0.0, 0.98, n_perm)
    q_idx = math.ceil((1.0 - 0.05) * n_perm) - 1
    accept, _, mode = _verdict(monkeypatch, null, float(null[q_idx]))
    assert mode == "permutation"
    assert not accept


def test_a_gain_just_above_the_null_quantile_is_accepted_and_reports_its_p_value(monkeypatch):
    """Four of 99 null draws above the gain clears the quantile; the reported add-one p-value is 5 / 100."""
    n_perm = 99
    null = np.linspace(0.0, 0.98, n_perm)
    accept, p, mode = _verdict(monkeypatch, null, float(null[95]))
    assert mode == "permutation"
    assert accept
    assert p == 0.05


def test_a_deep_node_can_still_split_when_the_gain_beats_every_null_draw(monkeypatch):
    """At depth 3 alpha is 0.05 / 8, below the smallest add-one p of 100 permutations; a gain above every draw is still accepted."""
    null = np.linspace(0.0, 0.5, 100)
    accept, p, _ = _verdict(monkeypatch, null, 1.0, alpha=0.05 / 8)
    assert accept
    assert p > 0.05 / 8


def test_clearly_significant_gain_is_accepted(monkeypatch):
    """A gain above every null draw is accepted with a small p-value."""
    null = np.linspace(0.0, 0.5, 99)
    accept, p, _ = _verdict(monkeypatch, null, 1.0)
    assert accept
    assert p < 0.05
