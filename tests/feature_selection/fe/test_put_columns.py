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


def test_put_column_run_takes_the_row_parallel_kernel(monkeypatch):
    """A run of columns into a C-contiguous matrix of the same dtype is written by the row-parallel kernel, with numpy's values; the other columns stay untouched."""
    from mlframe.feature_selection.filters import _fast_host_ops as fho

    calls = []
    real = fho._put_column_run_njit
    monkeypatch.setattr(fho, "_put_column_run_njit", lambda *a: (calls.append(a[1]), real(*a)))
    rng = np.random.default_rng(2)
    dst = rng.integers(-100, 100, size=(2049, 37)).astype(np.int8)
    src = rng.integers(-100, 100, size=(2049, 11)).astype(np.int8)
    want = _reference(dst, np.arange(13, 24), src)
    fho.put_column_run(dst, 13, src)
    assert calls == [13]
    np.testing.assert_array_equal(dst, want)


@pytest.mark.parametrize("case", ["other_dtype", "fortran_target", "one_d_source"])
def test_put_column_run_falls_back_with_numpy_values(case):
    """A source of another dtype, a Fortran-ordered target or a 1-D source take numpy's assignment, with numpy's values."""
    from mlframe.feature_selection.filters._fast_host_ops import put_column_run

    rng = np.random.default_rng(3)
    dst = rng.integers(-100, 100, size=(700, 9)).astype(np.int16)
    src = rng.integers(-100, 100, size=(700, 3)).astype(np.int8)
    if case == "fortran_target":
        dst = np.asfortranarray(dst)
        src = src.astype(np.int16)
    if case == "one_d_source":
        src = src[:, 0].astype(np.int16)
    width = 1 if src.ndim == 1 else src.shape[1]
    want = _reference(dst, np.arange(4, 4 + width), src.reshape(-1, width))
    put_column_run(dst, 4, src)
    np.testing.assert_array_equal(dst, want)
