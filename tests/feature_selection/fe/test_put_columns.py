"""``put_columns`` writes ``dst[:, cols] = src`` with numpy's values on every route (a run of columns, the row-parallel scatter, the numpy fallback)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fast_host_ops import put_columns


def _reference(dst: np.ndarray, cols, src: np.ndarray) -> np.ndarray:
    """numpy's own advanced-index assignment on a copy of ``dst``."""
    out = dst.copy()
    out[:, np.asarray(cols, dtype=np.int64)] = src
    return out


@pytest.mark.parametrize(
    "cols",
    [np.arange(3, 40), np.array([5]), np.array([0, 2, 3, 9, 41, 7]), np.arange(49, -1, -1), np.array([], dtype=np.int64)],
    ids=["run", "single", "scattered", "reversed", "empty"],
)
def test_put_columns_equals_numpy(cols):
    """Each route gives numpy's matrix, the columns outside ``cols`` untouched."""
    rng = np.random.default_rng(0)
    dst = rng.integers(-100, 100, size=(3001, 50)).astype(np.int8)
    src = rng.integers(-100, 100, size=(3001, cols.size)).astype(np.int8)
    want = _reference(dst, cols, src)
    put_columns(dst, cols, src)
    np.testing.assert_array_equal(dst, want)


def test_put_columns_falls_back_for_other_layouts():
    """A Fortran-ordered target and a source of another dtype take numpy's assignment, with numpy's values."""
    rng = np.random.default_rng(1)
    dst = np.asfortranarray(rng.normal(size=(500, 20)).astype(np.float32))
    src = rng.normal(size=(500, 4))  # double precision source, cast on assignment as numpy does
    cols = np.array([1, 7, 3, 19])
    want = _reference(dst, cols, src)
    put_columns(dst, cols, src)
    np.testing.assert_array_equal(dst, want)
