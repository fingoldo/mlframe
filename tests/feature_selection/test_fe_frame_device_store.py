"""The frame store keeps a view of the frame's column on the device once, serves it by identity, and never serves a copy, a refilled column or a dead owner's entry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_frame_device_store as fs


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """Switch the store on and start and end with it empty."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    fs.clear_frame_store()
    yield
    fs.clear_frame_store()


def _frame(n: int = 3001, p: int = 6) -> pd.DataFrame:
    """A frame built from one float32 matrix, so its columns are strided views of one block."""
    rng = np.random.default_rng(1)
    return pd.DataFrame(rng.standard_normal((n, p)).astype(np.float32), columns=[f"c{i}" for i in range(p)])


def _count_uploads(monkeypatch) -> list:
    """Record the shapes of the host arrays copied to the device."""
    seen: list = []
    real = cp.asarray

    def counting(obj, *a, **k):
        """Record one host copy."""
        if isinstance(obj, np.ndarray):
            seen.append(obj.shape)
        return real(obj, *a, **k)

    monkeypatch.setattr(cp, "asarray", counting)
    return seen


def test_views_upload_once_in_one_block_and_hit_afterwards(monkeypatch):
    """Six columns go up as ONE (6, n) copy, equal to the host values; asking again (fresh views of the same frame) uploads nothing."""
    X = _frame()
    seen = _count_uploads(monkeypatch)
    got = fs.frame_columns([X[c].to_numpy() for c in X.columns])
    assert got is not None and seen == [(6, 3001)], seen
    for j, g in enumerate(got):
        np.testing.assert_array_equal(cp.asnumpy(g), X.iloc[:, j].to_numpy())
    again = fs.frame_columns([X[c].to_numpy() for c in reversed(list(X.columns))])
    assert seen == [(6, 3001)], "a column held by the store was uploaded again"
    assert again is not None and again[0] is got[5]


def test_frame_matrix_equals_host_matrix_and_casts_to_the_asked_dtype():
    """The device matrix of some columns equals ``frame[names].to_numpy(dtype)``."""
    X = _frame()
    names = ["c4", "c1", "c3"]
    dev = fs.frame_matrix(X, names, np.float64)
    assert dev is not None and dev.dtype == np.float64
    np.testing.assert_array_equal(cp.asnumpy(dev), X[names].to_numpy(dtype=np.float64))


def test_copies_are_not_served():
    """A matrix copy (it owns its buffer) is not a view of a frame: the store declines it."""
    X = _frame()
    assert fs.frame_columns([X[c].to_numpy().copy() for c in X.columns]) is None


def test_a_column_refilled_in_place_is_uploaded_again():
    """The sampled probe notices an in-place refill, so the stale device column is not returned."""
    X = _frame()
    first = fs.frame_columns([X["c2"].to_numpy()])
    X.iloc[:, 2] = 7.0
    second = fs.frame_columns([X["c2"].to_numpy()])
    assert second is not None and first is not None
    np.testing.assert_array_equal(cp.asnumpy(second[0]), np.full(len(X), 7.0, dtype=np.float32))


def test_a_dead_owner_drops_its_entries():
    """When the frame is collected its entries go and their bytes are released."""
    X = _frame()
    fs.frame_columns([X[c].to_numpy() for c in X.columns])
    assert fs._BYTES[0] > 0
    del X
    import gc

    gc.collect()
    assert fs._BYTES[0] == 0 and not fs._STORE


def test_off_unless_switched_on(monkeypatch):
    """Without ``MLFRAME_FE_FRAME_STORE=1`` every call declines."""
    monkeypatch.delenv("MLFRAME_FE_FRAME_STORE")
    X = _frame()
    assert fs.frame_columns([X["c0"].to_numpy()]) is None


def test_auto_switches_the_store_on_only_for_a_device_with_enough_memory(monkeypatch):
    """``MLFRAME_FE_FRAME_STORE=auto`` serves the store on a device of 8 GB or more and declines on a smaller one or when the size cannot be read; the default stays off."""
    X = _frame()
    col = X["c0"].to_numpy()
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "auto")
    monkeypatch.setattr(fs, "_device_total_bytes", lambda: 4 << 30)
    assert fs.frame_columns([col]) is None
    monkeypatch.setattr(fs, "_device_total_bytes", lambda: 0)
    assert fs.frame_columns([col]) is None
    monkeypatch.setattr(fs, "_device_total_bytes", lambda: 8 << 30)
    assert fs.frame_columns([col]) is not None
    monkeypatch.delenv("MLFRAME_FE_FRAME_STORE")
    fs.clear_frame_store()
    assert fs.frame_columns([col]) is None
