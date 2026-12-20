"""The frame store sends the consecutive columns of a single-block frame as a view of the frame's memory, with the values the stacked host block gives."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_frame_device_store as store
from tests.conftest import _need_cuda


def _frame(n: int = 5000, p: int = 12) -> pd.DataFrame:
    """Float32 columns held in one block (each column a contiguous run of the block's memory)."""
    rng = np.random.default_rng(5)
    return pd.DataFrame(rng.standard_normal((n, p)).astype(np.float32), columns=[f"c{j}" for j in range(p)])


def test_consecutive_columns_are_a_view_of_the_frame_memory():
    """Consecutive columns of a single-block frame give a read-only view sharing the frame's memory; a gap, a reversed order or another dtype gives none."""
    X = _frame()
    cols = [X[c].to_numpy() for c in X.columns]
    view = store._adjacent_rows(cols[2:7], np.dtype(np.float32))
    assert view is not None and view.shape == (5, len(X)) and not view.flags.writeable
    assert np.shares_memory(view, cols[2]) and np.array_equal(view, np.stack(cols[2:7]))
    assert store._adjacent_rows([cols[0], cols[2]], np.dtype(np.float32)) is None
    assert store._adjacent_rows([cols[3], cols[2]], np.dtype(np.float32)) is None
    assert store._adjacent_rows(cols[:3], np.dtype(np.float64)) is None


@pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")
def test_stored_columns_equal_the_host_columns_with_and_without_the_view(monkeypatch):
    """The device columns of a single-block frame (sent as a view) and of a mixed-dtype frame (stacked on the host) equal the host columns; the view is taken for the single block."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    taken: list = []
    real = store._adjacent_rows

    def spy(arrs, target):
        """The view helper, its verdict recorded."""
        got = real(arrs, target)
        taken.append(got is not None)
        return got

    monkeypatch.setattr(store, "_adjacent_rows", spy)
    X = _frame()
    names = list(X.columns)
    got = store.frame_matrix(X, names, np.float32)
    assert got is not None, "the frame store is on (MLFRAME_FE_FRAME_STORE=1) and a device is usable"
    assert np.array_equal(cp.asnumpy(got), X.to_numpy())
    assert taken and all(taken)
    store.clear_frame_store()
    taken.clear()
    mixed = X.copy()
    mixed["c3"] = mixed["c3"].astype(np.float64)
    got = store.frame_matrix(mixed, names, np.float32)
    assert got is not None and np.array_equal(cp.asnumpy(got), mixed.to_numpy(dtype=np.float32))
    assert taken and not all(taken)
    store.clear_frame_store()
