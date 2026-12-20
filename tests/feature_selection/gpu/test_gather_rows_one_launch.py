"""``gather_rows`` reads contiguous columns of the output's dtype through a table of their addresses in one launch (no stacked copy) and equals the stacked take; other columns keep the stack."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters import _device_blocks as B


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int8, np.uint8, np.int32, np.int64])
@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("k", [1, 3, B.GATHER_GROUP + 5])
def test_pointer_gather_equals_the_stacked_take(monkeypatch, dtype, idx_dtype, k):
    """Every column type, more columns than one stack group; int64 row indices are gathered with no stack, int32 ones through the stack (equal either way)."""
    r = np.random.default_rng(k)
    cols = [cp.asarray((r.standard_normal(3000) * 10).astype(dtype)) for _ in range(k)]
    rows = cp.asarray(r.integers(0, 3000, 777).astype(idx_dtype))
    want = cp.stack(cols)[:, rows]
    if idx_dtype == np.int64:
        monkeypatch.setattr(cp, "stack", lambda *a, **kw: pytest.fail("a stack was built"))
    got = B.gather_rows(cp, cols, rows)
    assert got.dtype == np.dtype(dtype) and bool(cp.array_equal(got, want))
    out = cp.full((k, 777), 7, dtype=dtype)
    assert B.gather_rows(cp, cols, rows, out) is out and bool(cp.array_equal(out, want))


def test_strided_columns_keep_the_stacked_take():
    """A non-contiguous column (a view of a matrix column) goes through the stack and take."""
    m = cp.asarray(np.arange(40, dtype=np.float32).reshape(10, 4))
    cols = [m[:, 1], m[:, 3]]
    rows = cp.asarray(np.array([9, 0, 4]))
    assert bool(cp.array_equal(B.gather_rows(cp, cols, rows), cp.stack(cols)[:, rows]))
