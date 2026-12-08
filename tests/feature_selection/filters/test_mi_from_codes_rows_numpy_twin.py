"""The numpy twin of _mi_from_codes_rows_njit agrees with the reference loop on the same seeds."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_mi_null_max as om


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_rows_mi_twin_matches_reference_loop(seed):
    """Test rows mi twin matches reference loop."""
    rng = np.random.default_rng(seed)
    n, k, n_bins = 400, 6, 8
    codes = rng.integers(0, n_bins, size=(k, n)).astype(np.int32)
    codes[2] = codes[1]  # a duplicate row must give the same MI in both forms
    y = rng.integers(-1, 3, size=n).astype(np.int64)
    ref = np.asarray(getattr(om._mi_from_codes_rows_njit, "py_func", om._mi_from_codes_rows_njit)(codes, y, n_bins))
    got = om._mi_from_codes_rows_numpy(codes, y, n_bins)
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)
    assert got[1] == pytest.approx(got[2], rel=0, abs=0)
