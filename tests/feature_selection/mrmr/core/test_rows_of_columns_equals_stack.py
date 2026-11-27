"""``rows_of_columns`` equals ``np.stack`` for strided frame columns, contiguous columns and mixes of both."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._fast_host_ops import rows_of_columns


def _cols(frame):
    """The frame's columns as numpy views."""
    return [frame[c].to_numpy() for c in frame.columns]


def test_strided_frame_columns_equal_stack():
    """Columns of a frame built from a 2-D array without a copy (strided views of one matrix)."""
    m = np.random.default_rng(0).standard_normal((3000, 40)).astype(np.float32)
    cols = _cols(pd.DataFrame(m, copy=False))
    got = rows_of_columns(cols)
    assert got.flags.c_contiguous and got.dtype == np.float32
    assert np.array_equal(got, np.stack(cols))


def test_subset_and_reordered_strided_columns_equal_stack():
    """A reordered subset of the strided columns."""
    m = np.random.default_rng(1).standard_normal((2500, 64)).astype(np.float32)
    cols = _cols(pd.DataFrame(m, copy=False))
    pick = [cols[i] for i in (50, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20)]
    assert np.array_equal(rows_of_columns(pick), np.stack(pick))


def test_mixed_contiguous_and_strided_and_few_columns():
    """Contiguous columns, strided columns, a run too short for the tiled copy, and a dtype promotion."""
    rng = np.random.default_rng(2)
    m = rng.standard_normal((1800, 20)).astype(np.float32)
    strided = _cols(pd.DataFrame(m, copy=False))
    flat = [rng.standard_normal(1800).astype(np.float32) for _ in range(5)]
    mixed = strided[:10] + flat + strided[12:14]
    assert np.array_equal(rows_of_columns(mixed), np.stack(mixed))
    assert np.array_equal(rows_of_columns(strided[:3]), np.stack(strided[:3]))
    wide = [*strided[:9], flat[0].astype(np.float64)]
    got = rows_of_columns(wide)
    assert got.dtype == np.float64 and np.array_equal(got, np.stack(wide))
