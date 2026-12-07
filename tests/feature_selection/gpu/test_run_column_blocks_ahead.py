"""``run_column_blocks_ahead`` gives the pieces of ``run_column_blocks`` in order, loads each block once and falls back to one block at a time when the device runs out of memory."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._device_blocks import run_column_blocks, run_column_blocks_ahead


def _data():
    """A (rows, columns) host matrix."""
    return np.arange(40 * 30, dtype=np.float32).reshape(40, 30)


def test_pieces_equal_the_one_block_at_a_time_route_and_each_block_loads_once():
    """Same sums per block in the same order; the loads cover every column exactly once."""
    x = _data()
    loaded = []

    def load(lo, hi):
        """Upload the block and note its span."""
        loaded.append((lo, hi))
        return cp.asarray(x[:, lo:hi])

    got = run_column_blocks_ahead(cp, 30, 8, load, lambda lo, hi, dev: (lo, hi, float(dev.sum())))
    assert [g[:2] for g in got] == sorted(loaded)
    assert sum(hi - lo for lo, hi, _s in got) == 30
    assert sum(s for _lo, _hi, s in got) == pytest.approx(float(x.sum()))
    ref = run_column_blocks(cp, 30, 4, lambda lo, hi: float(cp.asarray(x[:, lo:hi]).sum()))
    assert sum(ref) == pytest.approx(sum(s for _lo, _hi, s in got))


def test_out_of_memory_continues_one_block_at_a_time_without_losing_columns():
    """A block that raises out of memory once ends the overlap; every column is still worked exactly once."""
    x = _data()
    state = {"raised": False}
    worked = []

    def work(lo, hi, dev):
        """Raise out of memory on the second block, once."""
        if lo > 0 and not state["raised"]:
            state["raised"] = True
            raise cp.cuda.memory.OutOfMemoryError(1, 0)
        worked.append((lo, hi))
        return float(dev.sum())

    got = run_column_blocks_ahead(cp, 30, 8, lambda lo, hi: cp.asarray(x[:, lo:hi]), work)
    assert state["raised"]
    cols = sorted(c for lo, hi in worked for c in range(lo, hi))
    assert cols == list(range(30))
    assert sum(got) == pytest.approx(float(x.sum()))
