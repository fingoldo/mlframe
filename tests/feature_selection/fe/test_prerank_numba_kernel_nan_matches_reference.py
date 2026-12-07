"""The fast-math numba pre-rank kernel keeps a NaN column NaN (as the numpy reference does) and agrees with it on finite columns."""

import numpy as np

from mlframe.feature_selection.filters._fe_interaction_prerank_kernels import discrete_score_numba, discrete_score_numpy


def test_prerank_numba_kernel_nan_column_matches_reference():
    """A NaN in one column makes that score NaN in both variants; the other columns agree to rounding."""
    rng = np.random.default_rng(0)
    zv = rng.standard_normal((500, 6))
    zv2 = rng.standard_normal((500, 6))
    yc = rng.standard_normal((500, 3))
    zv[3, 2] = np.nan
    got = discrete_score_numba(zv, zv2, yc)
    want = discrete_score_numpy(zv, zv2, yc)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    assert np.isnan(got[2])
    ok = ~np.isnan(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-9)
