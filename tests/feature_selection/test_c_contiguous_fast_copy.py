"""``c_contiguous`` equals ``np.ascontiguousarray`` for column-major float matrices (with and without a dtype change) and passes everything else through."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fast_host_ops import c_contiguous


@pytest.mark.parametrize("src,dst", [(np.float32, None), (np.float64, None), (np.float32, np.float64), (np.float64, np.float32)])
def test_column_major_matrix_copy_matches_numpy(src, dst):
    """A large F-ordered matrix with ragged tile edges is copied to C order, converted when asked, with the same values as numpy."""
    a = np.asfortranarray(np.random.default_rng(1).standard_normal((1103, 997)).astype(src))
    got = c_contiguous(a, dtype=dst)
    ref = np.ascontiguousarray(a, dtype=dst)
    assert got.flags.c_contiguous and got.dtype == ref.dtype
    np.testing.assert_array_equal(got, ref)


def test_transposed_c_matrix_and_other_inputs_match_numpy():
    """The transpose of a C matrix (column-major) is handled; small, 1-D, integer and C-ordered inputs go through numpy unchanged."""
    c = np.random.default_rng(2).standard_normal((1500, 800)).astype(np.float32)
    np.testing.assert_array_equal(c_contiguous(c.T), np.ascontiguousarray(c.T))
    for x in (np.asfortranarray(c[:20, :20]), np.arange(10.0), np.arange(2_000_000).reshape(2000, 1000), c):
        np.testing.assert_array_equal(c_contiguous(x), np.ascontiguousarray(x))
