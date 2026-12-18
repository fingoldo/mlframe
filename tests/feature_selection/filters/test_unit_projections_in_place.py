"""The collinearity projections of a frame built from a row-major matrix read the matrix in place and give the transposed-block path's bits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _fast_host_ops
from mlframe.feature_selection.filters import _mrmr_degenerate as D


def _frames(n=5000, p=70, seed=0):
    """The same float32 values as a frame over one row-major matrix and as a frame of separate contiguous columns, with NaNs, an infinity and a constant column."""
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, p), dtype=np.float32)
    M[rng.random((n, p)) < 0.01] = np.nan
    M[7, 3] = np.inf
    M[:, 11] = 2.5
    names = [f"x{j}" for j in range(p)]
    in_place = pd.DataFrame(M, columns=names, copy=False)
    separate = pd.DataFrame({name: np.ascontiguousarray(M[:, j]) for j, name in enumerate(names)})
    basis = rng.standard_normal((n, 3))
    return in_place, separate, names, basis


def test_matrix_projections_equal_the_block_path(monkeypatch):
    """``good`` and ``proj`` from the in-place kernel equal those of the transposed blocks bit for bit, and the in-place frame makes no transpose."""
    in_place, separate, names, basis = _frames()
    calls = []
    real = _fast_host_ops.rows_of_columns
    monkeypatch.setattr(_fast_host_ops, "rows_of_columns", lambda cols: calls.append(len(cols)) or real(cols))
    g_block, p_block = D._unit_projections(separate, names, basis)
    assert calls
    calls.clear()
    g_mat, p_mat = D._unit_projections(in_place, names, basis)
    assert calls == []
    np.testing.assert_array_equal(g_mat, g_block)
    np.testing.assert_array_equal(p_mat, p_block)
    assert not g_mat[11] and g_mat.sum() == len(names) - 1


def test_mixed_live_list_keeps_positions():
    """A live list mixing matrix columns and separate columns, out of order, gets each column's result at its own position."""
    in_place, separate, _names, basis = _frames(seed=1)
    mixed = in_place.copy(deep=False)
    mixed["s0"] = separate["x5"].to_numpy().copy()
    live = ["x40", "s0", "x2", "x69", "x11"]
    g, p = D._unit_projections(mixed, live, basis)
    g_ref, p_ref = D._unit_projections(separate, ["x40", "x5", "x2", "x69", "x11"], basis)
    np.testing.assert_array_equal(g, g_ref)
    np.testing.assert_array_equal(p, p_ref)
