"""The degenerate-column audit gives the same verdicts for a frame built from one 2-D array (strided columns: tiled transposes and the one-pass candidate confirmation) as for the same data in separate arrays."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._mrmr_degenerate import audit_degenerate_columns


def _data(n=40000, k=60, seed=0):
    """Random float32 columns with an exact duplicate, a negated scaled copy, a near copy (not collinear to tolerance), a constant, an all-NaN column and NaN-holding copies."""
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, k)).astype(np.float32)
    m[:, 10] = m[:, 3]
    m[:, 11] = -2.5 * m[:, 4] + 7.0
    m[:, 12] = m[:, 5] + 0.05 * rng.standard_normal(n).astype(np.float32)
    m[:, 13] = 4.0
    m[:, 14] = np.nan
    m[:, 20] = m[:, 6]
    m[::997, 6] = np.nan
    m[::997, 20] = np.nan
    m[:, 30] = 0.5 * m[:, 31] - 3.0
    return m


def test_matrix_frame_verdicts_equal_separate_arrays_streaming_pass():
    """With the streaming collinearity pass forced, a one-matrix frame and a frame of separate column arrays are judged alike."""
    m = _data()
    names = [f"c{j}" for j in range(m.shape[1])]
    one = pd.DataFrame(m, columns=names, copy=False)
    sep = pd.DataFrame({c: np.ascontiguousarray(m[:, j]) for j, c in enumerate(names)})
    a = audit_degenerate_columns(one, max_collinearity_cols=2)
    b = audit_degenerate_columns(sep, max_collinearity_cols=2)
    assert a == b
    assert a["c10"] == "duplicate_of:c3" and a["c13"] == "constant" and a["c14"] == "all_nan"
    assert a["c11"] == "collinear_with:c4" and a["c31"] == "collinear_with:c30" and a["c20"].startswith(("collinear_with:c6", "duplicate_of:c6"))
    assert "c12" not in a and "c5" not in a


def test_matrix_frame_with_a_foreign_column_still_confirms_every_pair():
    """A column that is not a view of the frame matrix (an int8 column) next to the matrix columns: the matrix pairs are confirmed in one pass, the rest one by one."""
    m = _data(seed=1)
    names = [f"c{j}" for j in range(m.shape[1])]
    one = pd.DataFrame(m, columns=names, copy=False)
    one["flag"] = (m[:, 0] > 0).astype(np.int8)
    one["flag2"] = one["flag"] * 3
    got = audit_degenerate_columns(one, max_collinearity_cols=2)
    assert got["c11"] == "collinear_with:c4" and got["c31"] == "collinear_with:c30"
