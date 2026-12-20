"""The branch-free degenerate-column scan gives the reference scan's counts, ``varies`` flags and hash lanes bit for bit; the integer column key runs it, float blocks and columns the shared scan."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _mrmr_degenerate as dg


def _outputs(kernel, A: np.ndarray, width: int = 128) -> tuple:
    """The four outputs of ``kernel`` over every column of ``A``, in ranges of ``width`` columns."""
    k = A.shape[1]
    bits = A.view(np.dtype(f"uint{8 * A.dtype.itemsize}")) if A.dtype.kind in "fiu" else A.view(np.uint8)
    out = (np.empty(k, np.int64), np.empty(k, np.int64), np.empty(k, np.bool_), np.empty((k, 2), np.uint64))
    for j in range(0, k, width):
        kernel(A, bits, j, min(k, j + width), *out)
    return out


def _edge_matrix(dtype) -> np.ndarray:
    """Columns that exercise every branch of the reference: all-NaN, leading NaN then constant, constant, infinities, signed zeros, NaN inside a constant run, alternating NaN and -inf."""
    rng = np.random.default_rng(0)
    E = rng.standard_normal((997, 300)).astype(dtype)
    E[:, 0] = np.nan
    E[:5, 1] = np.nan
    E[5:, 1] = 3.0
    E[:, 2] = 7.0
    E[::3, 3] = np.inf
    E[:, 4] = -0.0
    E[::2, 4] = 0.0
    E[:, 5] = np.inf
    E[0, 6] = np.nan
    E[1:, 6] = 2.0
    E[50, 6] = np.nan
    E[:, 7] = np.where(np.arange(997) % 2, np.nan, -np.inf)
    return E


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("rows", [997, 1])
def test_branchfree_equals_reference_on_float_edges(dtype, rows):
    """Float blocks, a one-row block included: the same four outputs."""
    A = np.ascontiguousarray(_edge_matrix(dtype)[:rows])
    for want, got in zip(_outputs(dg._column_scan_njit, A), _outputs(dg._column_scan_branchfree_njit, A)):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.int64, np.uint16])
def test_branchfree_equals_reference_on_integers(dtype):
    """Integer columns (the single-column key hashes them): the same outputs, a constant column included."""
    A = np.random.default_rng(1).integers(0, 5, size=(503, 40)).astype(dtype)
    A[:, 3] = 2
    for want, got in zip(_outputs(dg._column_scan_njit, A), _outputs(dg._column_scan_branchfree_njit, A)):
        np.testing.assert_array_equal(got, want)


def test_block_scan_and_float_key_run_the_shared_scan_and_integer_key_the_branchfree_kernel(monkeypatch):
    """``_scan_float_block`` reads a float block through the shared column scan and ``_lanes_key`` keys a float column by its scan lanes, so a block column's key equals the column's own;
    an integer column is still keyed by the branch-free kernel."""
    from mlframe.feature_selection.filters import _frame_column_scan as fcs

    calls = {"matrix": 0, "column": 0, "branchfree": 0}
    real_matrix, real_column, real_bf = fcs.scan_matrix, fcs.scan_column, dg._column_scan_branchfree_njit

    def _count(name, fn):
        """``fn``, counted under ``name``."""

        def _run(*a, **k):
            """Count the call and run it."""
            calls[name] += 1
            return fn(*a, **k)

        return _run

    monkeypatch.setattr(fcs, "scan_matrix", _count("matrix", real_matrix))
    monkeypatch.setattr(fcs, "scan_column", _count("column", real_column))
    monkeypatch.setattr(dg, "_column_scan_branchfree_njit", _count("branchfree", real_bf))
    A = np.ascontiguousarray(_edge_matrix(np.float32)[:, :200])
    n_nan, n_fin, varies, lanes = dg._scan_float_block(A)
    assert calls == {"matrix": 1, "column": 0, "branchfree": 0}
    key = dg._lanes_key(np.ascontiguousarray(A[:, 9]))
    assert calls["column"] == 1 and calls["branchfree"] == 0
    assert key == fcs.lanes_key(lanes[9])
    assert n_nan[0] == A.shape[0] and n_fin[2] == A.shape[0] and n_fin[5] == 0 and not varies[2] and varies[9]
    dg._lanes_key(np.arange(50, dtype=np.int32))
    assert calls["branchfree"] == 1
