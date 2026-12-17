"""The column stores split a staged group into per-column device arrays with one scatter launch: each row is its own allocation and equals the reference copy per row, for every element width."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _device_row_split as store


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32, np.float64, np.int64])
@pytest.mark.parametrize("k", [2, 7, 40])
def test_scatter_rows_equal_the_rows(dtype, k):
    """Every row comes back bit for bit, in its own buffer (no shared memory between rows or with the staging block)."""
    r = np.random.default_rng(k)
    host = (r.standard_normal((k, 3001)) * 50).astype(dtype)
    block = cp.asarray(host)
    rows = store.split_rows(cp, block)
    assert len(rows) == k
    for j, row in enumerate(rows):
        np.testing.assert_array_equal(cp.asnumpy(row), host[j])
        assert row.base is None or row.base is row
    ptrs = {int(row.data.ptr) for row in rows}
    assert len(ptrs) == k
    block[:] = 0  # the rows do not alias the block
    np.testing.assert_array_equal(cp.asnumpy(rows[-1]), host[-1])


def test_single_row_is_the_block_without_a_copy():
    """A group of one column keeps the staged block as the column (no launch)."""
    block = cp.arange(10, dtype=cp.float32).reshape(1, 10)
    (row,) = store.split_rows(cp, block)
    assert int(row.data.ptr) == int(block.data.ptr) and row.shape == (10,)


def test_reference_copy_path_under_the_switch(monkeypatch):
    """``MLFRAME_FE_FRAME_STORE_SCATTER=0`` restores the copy per row, with the same rows."""
    host = np.arange(30, dtype=np.float32).reshape(3, 10)
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE_SCATTER", "0")
    monkeypatch.setattr(store, "kernel", lambda *a, **k: pytest.fail("scatter used under the switch"))
    rows = store.split_rows(cp, cp.asarray(host))
    for j, row in enumerate(rows):
        np.testing.assert_array_equal(cp.asnumpy(row), host[j])


def test_default_path_uses_the_scatter(monkeypatch):
    """By default a multi-row group goes through the scatter kernel, not a copy per row."""
    used = []
    real = store.kernel

    def _spy(cp_mod, dtype):
        """Record the element width the scatter was asked for."""
        used.append(np.dtype(dtype).itemsize)
        return real(cp_mod, dtype)

    monkeypatch.setattr(store, "kernel", _spy)
    store.split_rows(cp, cp.ones((4, 100), dtype=cp.float32))
    assert used == [4]
