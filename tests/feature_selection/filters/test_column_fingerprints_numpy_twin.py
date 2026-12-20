"""The numpy twin of column_fingerprints returns the reference loop's fingerprints bit for bit, on the same seeds."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _numba_utils_root_decision as rd


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_fingerprint_twin_matches_reference_loop(seed):
    """Test fingerprint twin matches reference loop."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((300, 40)).astype(np.float32)
    X[:, 7] = X[:, 3]  # a duplicate column must hash to the same fingerprint in both forms
    raw = np.ascontiguousarray(X).view(np.uint32)
    ref = getattr(rd.column_fingerprints, "py_func", rd.column_fingerprints)(raw)
    got = rd.column_fingerprints_numpy(raw)
    np.testing.assert_array_equal(got, ref)
    assert (got[3] == got[7]).all()


@pytest.mark.parametrize("seed", [0, 1])
def test_fingerprint_twin_matches_reference_on_float64(seed):
    """Test fingerprint twin matches reference on float64."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((200, 17))
    raw = np.ascontiguousarray(X).view(np.uint64)
    ref = getattr(rd.column_fingerprints, "py_func", rd.column_fingerprints)(raw)
    np.testing.assert_array_equal(rd.column_fingerprints_numpy(raw), ref)
