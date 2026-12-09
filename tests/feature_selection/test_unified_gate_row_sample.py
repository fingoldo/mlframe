"""The row sample behind the blocked raw-MI floor's memo key equals the per-column strided slices, for columns of one matrix and for loose ones."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._unified_fe_gate import _row_sample_of_columns


def _reference(frame, cols, step, dtype):
    """The per-column strided slices, stacked."""
    return np.stack([np.asarray(frame[c].to_numpy(), dtype=dtype)[::step] for c in cols])


def test_sample_of_frame_built_from_one_matrix_matches_per_column_slices():
    """A frame built from a C-ordered float32 array: columns are views of one base, read as a row slice of it."""
    m = np.random.default_rng(2).standard_normal((5000, 30)).astype(np.float32)
    df = pd.DataFrame(m, columns=[f"c{j}" for j in range(30)])
    cols = [f"c{j}" for j in (3, 7, 8, 29, 0)]
    for dt in (np.float32, np.float64):
        got = _row_sample_of_columns(df, cols, 7, dt)
        np.testing.assert_array_equal(got, _reference(df, cols, 7, dt))
        assert got.dtype == np.dtype(dt)


def test_sample_of_loose_columns_matches_per_column_slices():
    """Columns of separate arrays take the fallback and give the same sample."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame({f"c{j}": rng.standard_normal(3000) for j in range(5)})
    cols = list(df.columns)
    np.testing.assert_array_equal(_row_sample_of_columns(df, cols, 5, np.float32), _reference(df, cols, 5, np.float32))
