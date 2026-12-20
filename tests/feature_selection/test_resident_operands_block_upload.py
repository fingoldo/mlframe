"""``resident_operands`` returns what ``resident_operand`` returns per column, shares its cache entries, and uploads the missing columns in blocks."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_resident_operands as ro


@pytest.fixture(autouse=True)
def _clean_cache():
    """Start and end each test with an empty operand cache."""
    ro.clear_fe_resident_operands()
    yield
    ro.clear_fe_resident_operands()


def _cols(k: int = 12, n: int = 5001) -> list:
    """``k`` distinct float32 columns."""
    rng = np.random.default_rng(2)
    return [rng.standard_normal(n).astype(np.float32) for _ in range(k)]


def test_block_upload_equals_per_column_and_counts_one_copy(monkeypatch):
    """Twelve missing columns come back equal to the per-column form after ONE host-to-device copy."""
    cols = _cols()
    copies: list = []
    real = cp.asarray

    def counting(obj, *a, **k):
        """Record the host column data copied to the device (the uint64 address table of the one-launch row split is metadata, not a column upload)."""
        if isinstance(obj, np.ndarray) and obj.dtype != np.uint64:
            copies.append(obj.shape)
        return real(obj, *a, **k)

    monkeypatch.setattr(cp, "asarray", counting)
    got = ro.resident_operands(cols, dtype=np.float32)
    monkeypatch.setattr(cp, "asarray", real)
    assert copies == [(12, 5001)], copies
    for g, c in zip(got, cols):
        np.testing.assert_array_equal(cp.asnumpy(g), c)


def test_entries_are_shared_with_resident_operand_and_hit_on_repeat():
    """A column cached by the block form is the same device array ``resident_operand`` returns, and a repeat call uploads nothing."""
    cols = _cols(6)
    first = ro.resident_operands(cols, dtype=np.float32)
    again = ro.resident_operands(cols, dtype=np.float32)
    assert all(a is b for a, b in zip(first, again))
    assert ro.resident_operand(cols[3], ("x",), dtype=np.float32) is first[3]


def test_only_the_missing_columns_go_up():
    """With half of the columns cached the other half is uploaded as one block of that many columns."""
    cols = _cols(8)
    ro.resident_operands(cols[:4], dtype=np.float32)
    seen: list = []
    real = cp.asarray

    def counting(obj, *a, **k):
        """Record the host column data copied to the device (the uint64 address table of the one-launch row split is metadata, not a column upload)."""
        if isinstance(obj, np.ndarray) and obj.dtype != np.uint64:
            seen.append(obj.shape)
        return real(obj, *a, **k)

    cp.asarray = counting
    try:
        out = ro.resident_operands(cols, dtype=np.float32)
    finally:
        cp.asarray = real
    assert seen == [(4, 5001)], seen
    for g, c in zip(out, cols):
        np.testing.assert_array_equal(cp.asnumpy(g), c)


def test_mixed_dtypes_and_lengths_keep_their_own_form():
    """Columns of different dtype or length are not stacked together and each keeps its dtype when none is asked for."""
    a = np.arange(100, dtype=np.float32)
    b = np.arange(100, dtype=np.float64)
    c = np.arange(50, dtype=np.float32)
    out = ro.resident_operands([a, b, c])
    assert [o.dtype for o in out] == [np.float32, np.float64, np.float32]
    assert [o.shape for o in out] == [(100,), (100,), (50,)]


def test_columns_of_a_frame_come_from_the_frame_store_and_are_shared(monkeypatch):
    """With ``frame`` the missing columns are the frame store's device arrays themselves (one copy on the device for the store and the cache), equal to the plain upload, and a second call uploads nothing."""
    import pandas as pd

    from mlframe.feature_selection.filters import _fe_frame_device_store as fs

    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    fs.clear_frame_store()
    cols = _cols(6)
    frame = pd.DataFrame({f"c{j}": c for j, c in enumerate(cols)})
    names = list(frame.columns)
    got = ro.resident_operands([frame[c].to_numpy() for c in names], dtype=np.float32, frame=frame, names=names)
    for g, c in zip(got, cols):
        np.testing.assert_array_equal(cp.asnumpy(g), c)
    stored = fs.frame_columns([frame[c].to_numpy() for c in names], np.float32)
    assert all(a is b for a, b in zip(got, stored))
    copies: list = []
    real = cp.asarray
    monkeypatch.setattr(cp, "asarray", lambda obj, *a, **k: (copies.append(1) if isinstance(obj, np.ndarray) else None, real(obj, *a, **k))[1])
    again = ro.resident_operands([frame[c].to_numpy() for c in names], dtype=np.float32, frame=frame, names=names)
    assert all(a is b for a, b in zip(got, again)) and not copies
    fs.clear_frame_store()
