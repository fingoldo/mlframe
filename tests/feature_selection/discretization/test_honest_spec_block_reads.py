"""The honest spec reads the float32 columns of a frame built from a row-major matrix in blocks: the finite pass over the matrix and the block copies the pooled edge search sorts give the
spec the per-column reads gave (a column of such a frame strides the whole matrix when read on its own)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _adaptive_nbins, _honest_spec
from mlframe.feature_selection.filters._fast_host_ops import columns_all_finite
from mlframe.feature_selection.filters._honest_spec import build_honest_spec


def _same(a, b) -> bool:
    """Deep equality of the spec dicts (arrays by value, NaN equal)."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(p, q) for p, q in zip(a, b))
    return bool(a == b)


def _row_major_frame(n: int, k: int, seed: int) -> pd.DataFrame:
    """A float32 frame whose columns are views of one C-ordered ``(n, k)`` matrix, with a NaN column, a low-cardinality column and a column of rounded values (ties)."""
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, k)).astype(np.float32)
    M[:, 1] = np.round(M[:, 1])
    M[:, 2] = np.round(M[:, 2] * 4) / 4
    M[rng.random(n) < 0.05, 3] = np.nan
    X = pd.DataFrame(M, columns=[f"c{j}" for j in range(k)], copy=False)
    assert X._get_column_array(0).base is not None and not X._get_column_array(0).flags.c_contiguous  # the strided layout under test
    return X


@pytest.mark.parametrize("jobs", [1, 4])
def test_block_reads_give_the_per_column_spec(monkeypatch, jobs):
    """Blocks of a few columns (several blocks, a last partial one) and the serial path both equal the spec of the same values held as contiguous columns."""
    n, k = 3000, 37
    X = _row_major_frame(n, k, seed=jobs)
    Xc = pd.DataFrame({c: np.ascontiguousarray(X[c].to_numpy()) for c in X.columns})
    rng = np.random.default_rng(7)
    y = (X["c0"].to_numpy() + rng.normal(size=n) > 0).astype(int)
    cols = [*X.columns, "missing"]
    monkeypatch.setattr(_adaptive_nbins, "_resolve_edge_jobs", lambda *a, **kw: jobs)
    monkeypatch.setattr(_honest_spec, "_EDGE_BLOCK_BYTES", 5 * 4 * n)  # 16 columns per block (the floor), three blocks
    from mlframe.feature_selection.filters import _fast_host_ops

    blocks, finite_passes = [], []
    real_rows, real_finite = _fast_host_ops.rows_of_columns, _fast_host_ops.columns_all_finite
    monkeypatch.setattr(_fast_host_ops, "rows_of_columns", lambda columns: blocks.append(len(columns)) or real_rows(columns))
    monkeypatch.setattr(_fast_host_ops, "columns_all_finite", lambda columns: finite_passes.append(len(columns)) or real_finite(columns))
    got = build_honest_spec(X, cols, y, 3)
    assert finite_passes == [k]  # one finite pass over every float32 column
    # the pooled search copies the float32-exact columns (all but the NaN one) in blocks of 16; the serial path reads them one by one
    assert blocks == ([16, 16, 4] if jobs > 1 else [])
    monkeypatch.setattr(_fast_host_ops, "rows_of_columns", real_rows)
    want = build_honest_spec(Xc, cols, y, 3)
    assert got is not None and _same(got, want)


def test_an_infinite_value_still_makes_the_spec_unusable():
    """An infinity in a strided float32 column is found by the finite pass and the scan, so the spec declines as before."""
    X = _row_major_frame(500, 20, seed=3)
    X.iloc[7, 9] = np.inf
    y = np.arange(500) % 2
    assert build_honest_spec(X, list(X.columns), y, 3) is None


def test_columns_all_finite_matches_numpy():
    """Matrix-view groups (large and small), contiguous columns, integer and empty columns."""
    rng = np.random.default_rng(0)
    M = rng.standard_normal((257, 90)).astype(np.float32)
    M[5, 3] = np.nan
    M[200, 64] = np.inf
    M[0, 89] = -np.inf
    cols = [M[:, j] for j in range(90)]
    small = np.ascontiguousarray(rng.standard_normal((40, 5)))
    small[1, 2] = np.nan
    extra = [small[:, j] for j in range(5)] + [np.arange(4), np.array([1.0, np.nan]), np.empty(0, dtype=np.float32), np.ones(3, dtype=np.float64)]
    allc = cols + extra
    want = np.array([bool(np.isfinite(c).all()) for c in allc])
    np.testing.assert_array_equal(columns_all_finite(allc), want)
