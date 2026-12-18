"""``assemble_resident_matrix`` builds the same device matrix from a list of host columns as from the stacked host matrix, and shares the operands."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_resident_operands as ro


def test_columns_route_equals_the_matrix_route_and_reuses_the_operands(monkeypatch):
    """Four float32 columns (one strided): both routes give the same ``(n, 4)`` float32 device matrix, and the second route uploads nothing (every column is already resident)."""
    monkeypatch.setenv("MLFRAME_FE_RESIDENT_OPERANDS", "1")
    rng = np.random.default_rng(0)
    base = rng.standard_normal((3000, 6)).astype(np.float32)
    cols = [np.ascontiguousarray(base[:, j]) for j in range(3)] + [base[:, 4]]
    names = ["a", "b", "c", "d"]
    from_matrix = ro.assemble_resident_matrix(np.column_stack(cols), names, ("t", "m"), dtype=np.float32)
    uploads = []
    real = cp.asarray

    def spy(a, *args, **kwargs):
        """Count host arrays handed to the device."""
        if isinstance(a, np.ndarray):
            uploads.append(a.shape)
        return real(a, *args, **kwargs)

    monkeypatch.setattr(cp, "asarray", spy)
    from_columns = ro.assemble_resident_matrix(None, names, ("t", "c"), dtype=np.float32, columns=cols)
    assert uploads == []
    assert from_columns.shape == (3000, 4) and from_columns.dtype == np.float32
    assert bool((from_columns == from_matrix).all())
    np.testing.assert_array_equal(cp.asnumpy(from_columns), np.column_stack(cols))


def test_columns_of_another_dtype_are_cast_to_the_requested_one():
    """Float64 columns asked for as float32 give the float32 matrix of the cast values."""
    rng = np.random.default_rng(1)
    cols = [rng.standard_normal(500) for _ in range(2)]
    got = ro.assemble_resident_matrix(None, ["p", "q"], ("t", "d"), dtype=np.float32, columns=cols)
    np.testing.assert_array_equal(cp.asnumpy(got), np.column_stack(cols).astype(np.float32))


def test_column_major_host_gives_the_same_matrix_without_a_host_copy(monkeypatch):
    """A column-major host matrix (what ``DataFrame.to_numpy`` gives) is handed over column by column straight from its transpose: same device matrix as the
    row-major host of the same values, and ``c_contiguous`` never copies it (two full copies of a 33000 x 10000 subsample before)."""
    monkeypatch.setenv("MLFRAME_FE_RESIDENT_OPERANDS", "1")
    from mlframe.feature_selection.filters import _fast_host_ops

    rng = np.random.default_rng(2)
    c_host = rng.standard_normal((2000, 5)).astype(np.float32)
    f_host = np.asfortranarray(c_host)
    expected = ro.assemble_resident_matrix(c_host, list("vwxyz"), ("t", "row-major"), dtype=np.float32)
    copied = []
    real = _fast_host_ops.c_contiguous

    def spy(a, dtype=None):
        """Record every array ``c_contiguous`` is asked for."""
        copied.append(np.asarray(a).shape)
        return real(a, dtype)

    monkeypatch.setattr(_fast_host_ops, "c_contiguous", spy)
    got = ro.assemble_resident_matrix(f_host, list("vwxyz"), ("t", "column-major"), dtype=np.float32)
    assert copied == []
    assert got.shape == (2000, 5) and got.dtype == np.float32
    np.testing.assert_array_equal(cp.asnumpy(got), c_host)
    np.testing.assert_array_equal(cp.asnumpy(expected), c_host)


def test_row_major_host_is_transposed_a_block_of_columns_at_a_time(monkeypatch):
    """A row-major host is transposed and uploaded in blocks (two columns per block here, the odd last column joined to the block before it): the same device matrix,
    no transposed copy wider than a block, and the columns hit the cache entries the whole-matrix route made."""
    monkeypatch.setenv("MLFRAME_FE_RESIDENT_OPERANDS", "1")
    from mlframe.feature_selection.filters import _fast_host_ops

    rng = np.random.default_rng(3)
    host = rng.standard_normal((1500, 7)).astype(np.float32)
    names = [f"r{j}" for j in range(7)]
    whole = ro.assemble_resident_matrix(host, names, ("t", "whole"), dtype=np.float32)
    copied = []
    real = _fast_host_ops.c_contiguous

    def spy(a, dtype=None):
        """Record the shape of every array ``c_contiguous`` is asked for."""
        copied.append(np.asarray(a).shape)
        return real(a, dtype)

    monkeypatch.setattr(_fast_host_ops, "c_contiguous", spy)
    monkeypatch.setattr(ro, "_ASSEMBLE_BLOCK_BYTES", 2 * 1500 * 4)
    got = ro.assemble_resident_matrix(host, names, ("t", "blocks"), dtype=np.float32)
    assert copied == [(2, 1500), (2, 1500), (3, 1500)]
    np.testing.assert_array_equal(cp.asnumpy(got), host)
    assert bool((got == whole).all())
