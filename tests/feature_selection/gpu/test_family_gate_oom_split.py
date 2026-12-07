"""A device family gate that runs out of memory scores the block in two halves instead of handing the whole family to the host gate (which copied every resident batch back)."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import mlframe.feature_selection.filters._family_maxt_gate_device as gate


class _Fam:
    """A family whose construction runs out of memory above ``limit`` columns."""

    def __init__(self, cp_mod, block, y, n_y):
        self.k = sum(int(d.shape[1]) for d in block)
        if self.k > _Fam.limit:
            raise cp.cuda.memory.OutOfMemoryError(1, 0)
        self.first = int(cp.asnumpy(block[0][0, 0]))


_Fam.limit = 4


def test_oom_block_is_halved_and_keeps_column_order(monkeypatch):
    """Eight columns with room for four: two halves, answered in column order, each from a fresh family."""
    monkeypatch.setattr(gate, "_FamilyOnDevice", _Fam)
    dev = cp.arange(8, dtype=cp.int8)[None, :].repeat(3, axis=0)
    out = gate._each_fitting(cp, [dev], np.zeros(3, dtype=np.int64), 1, lambda fam: (fam.k, fam.first))
    assert out == [(4, 0), (4, 4)]


def test_single_column_oom_is_raised(monkeypatch):
    """A block that cannot be halved any further reports the failure, so the host gate answers."""
    monkeypatch.setattr(gate, "_FamilyOnDevice", _Fam)
    _Fam.limit = 0
    try:
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            gate._each_fitting(cp, [cp.zeros((3, 1), dtype=cp.int8)], np.zeros(3, dtype=np.int64), 1, lambda fam: fam.k)
    finally:
        _Fam.limit = 4
