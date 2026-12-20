"""The branch-free degenerate-column scan gives the reference scan's counts, ``varies`` flags and hash lanes bit for bit, and the block scan and the single-column key run it."""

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


def test_block_scan_and_column_key_run_the_branchfree_kernel(monkeypatch):
    """``_scan_float_block`` and ``_lanes_key`` call the branch-free kernel, and a block column's key equals the column's own key."""
    calls = []
    real = dg._column_scan_branchfree_njit
    monkeypatch.setattr(dg, "_column_scan_branchfree_njit", lambda *a: (calls.append(a[2:4]), real(*a))[1])
    A = np.ascontiguousarray(_edge_matrix(np.float32)[:, :200])
    n_nan, n_fin, varies, lanes = dg._scan_float_block(A)
    assert len(calls) == 2  # two ranges of the 200 columns
    key = dg._lanes_key(np.ascontiguousarray(A[:, 9]))
    assert len(calls) == 3
    assert key == (int(lanes[9, 0]), int(lanes[9, 1]))
    assert n_nan[0] == A.shape[0] and n_fin[2] == A.shape[0] and n_fin[5] == 0 and not varies[2] and varies[9]
