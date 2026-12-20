"""The row-inner tile kernels of ``_fast_host_ops`` write what their column-at-a-time versions write, and the stacking helpers that call them still equal ``np.stack``.

The column-at-a-time tiles walked 2048 rows down one column before the next one, a new page per row for each of the 16 columns of the tile; the row-inner kernels read a row's cache line
across the 16 columns before moving on (100000 x 168 of a 4000-column float32 matrix: 41.6 ms -> 13.5 ms).
"""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fast_host_ops as fho

_SHAPES = [(1, 1, 3), (130, 17, 40), (1000, 33, 64), (4099, 16, 50)]  # rows, picked columns, matrix width: k off and on a multiple of 16, n off the tile


def _case(n: int, k: int, width: int, dtype, seed: int):
    """A row-major matrix, an unsorted column pick and a permuted destination row per picked column."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n, width)).astype(dtype) if np.dtype(dtype).kind == "f" else rng.integers(-100, 100, (n, width)).astype(dtype)
    idx = rng.choice(width, size=min(k, width), replace=False).astype(np.int64)
    dest = rng.permutation(idx.size).astype(np.int64)
    return base, idx, dest


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int8, np.int16])
@pytest.mark.parametrize("shape", _SHAPES)
def test_row_inner_kernels_equal_the_column_tiles(shape, dtype):
    """Each of the four row-inner kernels fills ``out`` exactly as the kernel it replaces."""
    n, k, width = shape
    base, idx, dest = _case(n, k, width, dtype, seed=n + k)
    kk = idx.size
    want = np.zeros((kk, n), dtype=dtype)
    got = np.zeros((kk, n), dtype=dtype)
    fho._tiled_transpose_rows_njit(base, idx, dest, want)
    fho._tiled_transpose_rows_inner(base, idx, dest, got)
    np.testing.assert_array_equal(got, want)
    want[:] = 0
    got[:] = 0
    fho._tiled_transpose_njit(base, idx, want)
    fho._tiled_transpose_inner(base, idx, got)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(got, base[:, idx].T)
    want[:] = 0
    got[:] = 0
    fho._scatter_columns_to_rows_njit(base, idx, dest, want)
    fho._scatter_columns_to_rows_inner(base, idx, dest, got)
    np.testing.assert_array_equal(got, want)
    rows = np.random.default_rng(1).choice(n, size=max(1, n // 3), replace=False).astype(np.int64)
    want_r = np.zeros((kk, rows.size), dtype=dtype)
    got_r = np.zeros((kk, rows.size), dtype=dtype)
    fho._gather_rows_of_columns_njit(base, idx, dest, rows, want_r)
    fho._gather_rows_of_columns_inner(base, idx, dest, rows, got_r)
    np.testing.assert_array_equal(got_r, want_r)


def test_stacking_helpers_on_strided_frame_columns_equal_np_stack():
    """``rows_of_columns`` / ``rows_of_columns_at`` on views of a row-major matrix (the route that runs the row-inner kernels) give ``np.stack`` of the columns."""
    rng = np.random.default_rng(4)
    base = rng.standard_normal((3001, 90)).astype(np.float32)
    pick = [5, 70, 6, 7, 8, 9, 10, 11, 12, 13, 14, 40, 41, 42, 43, 44, 45, 46, 47, 48, 2]
    cols = [base[:, c] for c in pick]
    np.testing.assert_array_equal(fho.rows_of_columns(cols), np.stack(cols))
    rows = np.sort(rng.choice(3001, 700, replace=False))
    np.testing.assert_array_equal(fho.rows_of_columns_at(cols, rows, np.float32), np.stack([c[rows] for c in cols]))


def test_fe_stack_columns_gathers_frame_matrix_columns_in_parallel(monkeypatch):
    """``fe_stack_columns`` of frame-matrix views (unsorted, two matrices), standalone arrays, a wider dtype and a group too small to gather equals ``np.column_stack`` of the casts; the parallel
    gather served the frame columns."""
    from mlframe.feature_selection.filters._fe_frame_ops import fe_stack_columns

    rng = np.random.default_rng(9)
    a = rng.standard_normal((5003, 60)).astype(np.float32)
    b = rng.standard_normal((5003, 30)).astype(np.float32)
    small = rng.standard_normal((5003, 12)).astype(np.float32)
    cols = [a[:, j] for j in (3, 50, 4, 5, 6, 7, 8, 9, 10, 59)]
    cols += [rng.standard_normal(5003).astype(np.float32), rng.standard_normal(5003)]  # a standalone column and a double one
    cols += [b[:, j] for j in range(20, 30)]
    cols += [small[:, 1], small[:, 2]]  # two columns of a third matrix: below the gather's minimum
    calls = []
    real = fho._gather_columns_into_rowmajor

    def _spy(arr, idx, dest, out):
        """Records the gathered matrix width and gathers."""
        calls.append(arr.shape[1])
        real(arr, idx, dest, out)

    monkeypatch.setattr(fho, "_gather_columns_into_rowmajor", _spy)
    got = fe_stack_columns(cols, np.float32)
    np.testing.assert_array_equal(got, np.column_stack([np.asarray(c, dtype=np.float32) for c in cols]))
    assert sorted(calls) == [30, 60]


def test_fe_stack_columns_into_a_given_matrix_and_other_dtypes():
    """``out`` is filled in place; a double target of float32 frame columns takes the copy route and still equals the stack."""
    from mlframe.feature_selection.filters._fe_frame_ops import fe_stack_columns

    a = np.random.default_rng(10).standard_normal((777, 40)).astype(np.float32)
    cols = [a[:, j] for j in range(5, 25)]
    out = np.empty((777, 20), dtype=np.float32)
    assert fe_stack_columns(cols, np.float32, out=out) is out
    np.testing.assert_array_equal(out, a[:, 5:25])
    np.testing.assert_array_equal(fe_stack_columns(cols, np.float64), a[:, 5:25].astype(np.float64))
