"""The frame store uploads the strided columns of a row-major frame matrix through the tiled transpose (``rows_of_columns``), with the values ``np.stack`` gave."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from mlframe.feature_selection.filters import _fast_host_ops
from mlframe.feature_selection.filters import _fe_frame_device_store as store

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def _empty_store():
    """Each test starts and ends with an empty store."""
    store.clear_frame_store()
    yield
    store.clear_frame_store()


def _spy(monkeypatch) -> list:
    """Record the column counts ``rows_of_columns`` is asked to gather."""
    seen: list = []
    real = _fast_host_ops.rows_of_columns

    def spy(columns, out=None, dtype=None):
        """Record, then gather as production does."""
        seen.append(len(columns))
        return real(columns, out=out, dtype=dtype)

    monkeypatch.setattr(_fast_host_ops, "rows_of_columns", spy)
    return seen


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matrix_columns_go_through_the_tiled_transpose(monkeypatch, dtype):
    """Strided column views of one C-contiguous matrix, in the matrix's own dtype: gathered by ``rows_of_columns``, stored values equal to the host columns."""
    seen = _spy(monkeypatch)
    m = np.random.default_rng(0).standard_normal((5_000, 40)).astype(dtype)
    cols = [m[:, j] for j in (3, 4, 5, 9, 17, 30, 31, 39)]
    got = store.frame_columns(cols, dtype)
    assert got is not None and len(got) == len(cols)
    assert seen and sum(seen) == len(cols)
    for c, g in zip(cols, got):
        assert np.array_equal(cp.asnumpy(g), c)


def test_columns_cast_on_upload_go_through_the_tiled_transpose(monkeypatch):
    """A float dtype other than the columns' own is cast inside the tiled transpose (``rows_of_columns(..., dtype=)``), not by a strided cast of each column and a stack."""
    seen = _spy(monkeypatch)
    m = np.random.default_rng(1).standard_normal((3_000, 12))
    cols = [m[:, j] for j in range(0, 12, 2)]
    got = store.frame_columns(cols, np.float32)
    assert got is not None and len(got) == len(cols)
    assert seen and sum(seen) == len(cols)
    for c, g in zip(cols, got):
        assert np.array_equal(cp.asnumpy(g), c.astype(np.float32))
