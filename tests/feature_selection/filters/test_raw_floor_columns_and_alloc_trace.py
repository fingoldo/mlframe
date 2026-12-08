"""Raw-floor column names reach the local MI gate without a sub-frame copy, and the GPU allocation trace counts under its lock."""

from __future__ import annotations

import threading

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _extra_fe_families as ef
from mlframe.feature_selection.filters import _unified_fe_gate as gate
from mlframe.feature_selection.filters._gpu_alloc_trace import _TraceState, _TracingAllocator


def test_rare_category_passes_floor_columns_to_the_gate(monkeypatch):
    """``raw_floor_columns`` is forwarded to ``local_mi_gate`` as ``raw_columns`` while the floor frame stays ``X``."""
    seen = {}

    def _fake_gate(enc_df, y, raw_X=None, **kwargs):
        """Capture the floor arguments and keep nothing."""
        seen["raw_X"] = raw_X
        seen["raw_columns"] = kwargs.get("raw_columns")
        return []

    monkeypatch.setattr(gate, "local_mi_gate", _fake_gate)
    rng = np.random.default_rng(0)
    n = 400
    cat = np.where(rng.random(n) < 0.02, "rare", np.where(rng.random(n) < 0.5, "a", "b"))
    X = pd.DataFrame({"c": cat, "num": rng.standard_normal(n)})
    y = rng.integers(0, 2, n)
    ef.hybrid_rare_category_fe(X, y, cat_cols=["c"], mi_gate=True, raw_floor_columns=["num"])
    assert seen["raw_columns"] == ["num"]
    assert seen["raw_X"] is X


class _Pool:
    """A pool whose ``malloc`` hands out placeholders."""

    def malloc(self, size: int) -> int:
        """Return the size as the block."""
        return size

    def used_bytes(self) -> int:
        """Report nothing used."""
        return 0


def test_threaded_allocations_are_all_counted():
    """Concurrent stage threads lose no updates of the allocation counters."""
    state = _TraceState()
    alloc = _TracingAllocator(_Pool(), state)

    def _work() -> None:
        """Allocate many small blocks."""
        for _ in range(5000):
            alloc(8)

    threads = [threading.Thread(target=_work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert state.n_allocations == 20000
    assert state.total_bytes == 20000 * 8
