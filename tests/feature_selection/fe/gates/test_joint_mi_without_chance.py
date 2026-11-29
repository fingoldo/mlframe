"""The larger-operand floor compares the pair's joint MI less its chance level: a sparse joint table's plug-in MI is mostly bias."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_operand_floor import _joint_mi_without_chance


def _codes(seed: int, n: int, k: int):
    """Two independent operand code vectors over ``k`` bins and a target independent of both."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, k, n), rng.integers(0, k, n), rng.integers(0, 10, n)


def _plugin_mi(joint: np.ndarray, y: np.ndarray) -> float:
    """Plug-in mutual information (nats) of two integer code vectors."""
    table = np.zeros((int(joint.max()) + 1, int(y.max()) + 1))
    np.add.at(table, (joint, y), 1.0)
    p = table / table.sum()
    px, py = p.sum(axis=1, keepdims=True), p.sum(axis=0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())


def test_independent_operands_leave_almost_nothing_of_a_sparse_joint():
    """15 x 15 cells over 12000 rows against an independent target: the plug-in MI is tens of percent of a nat of pure bias, and almost none of it survives the correction."""
    a, b, y = _codes(0, 12000, 15)
    raw = _plugin_mi(a * 15 + b, y)
    left = _joint_mi_without_chance(raw, (0, 1), lambda i: (a, b)[i], y)
    assert raw > 0.08
    assert left < 0.25 * raw


def test_a_real_joint_signal_survives_the_correction():
    """A target that depends on the operands keeps most of its joint MI."""
    a, b, _ = _codes(1, 12000, 15)
    y = np.clip((a + b) // 3, 0, 9)
    raw = _plugin_mi(a * 15 + b, y)
    assert _joint_mi_without_chance(raw, (0, 1), lambda i: (a, b)[i], y) > 0.9 * raw


def test_missing_codes_return_the_value_unchanged():
    """No operand codes: the raw joint MI stands."""
    assert _joint_mi_without_chance(0.3, (0, 1), lambda i: None, np.zeros(10, dtype=np.int64)) == 0.3
