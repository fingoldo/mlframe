"""ConditionalPartnerGate.prefetch computes every strong operand's null in one device pass and caches exactly what the one-by-one path computes."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._mrmr_fe_step import _conditional_maxt as C

cp = pytest.importorskip("cupy")


def test_prefetch_equals_per_operand_nulls(monkeypatch):
    """Same observed vectors and floors, bit for bit, and no per-operand compute after the prefetch."""
    monkeypatch.setattr(C, "DEVICE_MIN_CELLS", 1)
    rng = np.random.default_rng(0)
    data = rng.integers(0, 8, (6000, 40)).astype(np.int8)
    y = (data[:, 0] + data[:, 1] + rng.integers(0, 3, 6000) > 8).astype(np.int64)
    strongs = [0, 3, 7, 11]
    ref = C.ConditionalPartnerGate(data, y, list(range(40)), seed=5)
    want = {s: ref._compute(s) for s in strongs}
    assert all(w is not None for w in want.values()), "the seeded target is not degenerate: every operand has a null"
    gate = C.ConditionalPartnerGate(data, y, list(range(40)), seed=5)
    gate.prefetch(strongs)
    assert sorted(gate._cache) == strongs
    for s in strongs:
        np.testing.assert_array_equal(gate._cache[s][0], want[s][0])
        assert gate._cache[s][1] == want[s][1]

    def _no_compute(_s):
        """Fail if an operand is recomputed."""
        raise AssertionError("per-operand compute after prefetch")

    monkeypatch.setattr(gate, "_compute", _no_compute)
    assert [gate.clears(20, s) for s in strongs] == [bool(want[s][0][20] > want[s][1]) for s in strongs]
