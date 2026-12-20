"""``column_contiguous_frame`` makes strided float columns contiguous with the same values, keeps the column order, dtypes and the other columns, and leaves what it cannot or should not touch."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._fast_host_ops import column_contiguous_frame


def _frame(n=60_000, k=20):
    """A frame built from a 2-D float32 array plus an int8, a category and a separate float64 column."""
    rng = np.random.default_rng(0)
    m = rng.standard_normal((n, k)).astype(np.float32)
    m[3, 2] = np.nan
    X = pd.DataFrame(m, columns=[f"f{i}" for i in range(k)], copy=False)
    extra = pd.DataFrame({"i8": rng.integers(0, 5, n).astype(np.int8), "cat": pd.Categorical(rng.integers(0, 4, n).astype(str)), "f64": rng.standard_normal(n)})
    return X, extra


def test_values_order_dtypes_and_contiguity():
    """Equal frame, contiguous float32 columns, other columns shared."""
    base, extra = _frame()
    for X in (base, pd.concat([extra[["i8"]], base, extra[["cat", "f64"]]], axis=1)):
        strided = X["f0"].to_numpy().strides[0] > 4
        Y = column_contiguous_frame(X, free_bytes=1 << 40)
        pd.testing.assert_frame_equal(Y, X)
        assert list(Y.columns) == list(X.columns) and (Y.dtypes == X.dtypes).all()
        if strided:
            assert Y["f0"].to_numpy().strides == (4,) and Y["f19"].to_numpy().flags.c_contiguous
    assert base["f0"].to_numpy().strides[0] > 4  # the plain frame is the strided case the helper exists for


def test_left_alone_when_small_nothing_strided_or_no_memory():
    """A small frame, a frame whose columns are contiguous already and a copy over the memory share are returned as they are."""
    small = _frame(n=1000)[0]
    assert column_contiguous_frame(small, free_bytes=1 << 40) is small
    X = _frame()[0]
    assert column_contiguous_frame(X, free_bytes=1000) is X
    Y = column_contiguous_frame(X, free_bytes=1 << 40)
    assert column_contiguous_frame(Y, free_bytes=1 << 40) is Y


def test_strided_columns_are_found_from_the_blocks_without_a_read_per_column(monkeypatch):
    """A frame with unique names is decided from its numpy blocks: one address read per block (a read per column cost 0.3 s at 10000 columns), the same result as the column-by-column
    grouping a frame with repeated names takes; a column slice of a wider matrix maps to its columns of that matrix."""
    from mlframe.feature_selection.filters import _fast_host_ops as H

    X, _extra = _frame(k=40)
    sub = X.iloc[:, 5:35]
    reads: list = []
    real = H._column_in_matrix
    monkeypatch.setattr(H, "_column_in_matrix", lambda c, _r=real: (reads.append(1), _r(c))[1])
    monkeypatch.setattr(H, "_strided_float_columns", lambda X: (_ for _ in ()).throw(AssertionError("read column by column")))
    got = H._strided_float_blocks(sub)
    assert len(reads) == 1 and len(got) == 1 and got[0][0] is X["f0"].to_numpy().base
    assert got[0][1] == [(q, j) for q, j in enumerate(range(5, 35))]  # (position in the frame, column of the matrix)
    Y = column_contiguous_frame(sub, free_bytes=1 << 40)
    pd.testing.assert_frame_equal(Y, sub)
    assert Y["f5"].to_numpy().strides == (4,)
    monkeypatch.undo()
    R = X.set_axis([f"f{j % 20}" for j in range(40)], axis=1)  # repeated names: the column-by-column grouping
    assert H._strided_float_blocks(R) is None
    Z = column_contiguous_frame(R, free_bytes=1 << 40)
    np.testing.assert_array_equal(Z.to_numpy(), R.to_numpy())
    assert all(Z.iloc[:, j].to_numpy().strides == (4,) for j in range(40))
