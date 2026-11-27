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
