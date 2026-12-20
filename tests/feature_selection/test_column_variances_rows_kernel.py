"""``column_variances`` of loose columns (no shared base matrix) takes the row-wise kernel: same values as the (n, k) kernel and as numpy, NaN for a non-finite column."""

import numpy as np

from mlframe.feature_selection.filters import _column_scan as cs


def test_rows_kernel_equals_matrix_kernel_and_numpy():
    """Variances of 40 unrelated float32 columns agree bit for bit with the (n, k) kernel and to rounding with ``np.var``; a column with a NaN gives NaN."""
    rng = np.random.default_rng(5)
    n, k = 20000, 40
    cols = [rng.standard_normal(n).astype(np.float32) * (j + 1) + 100.0 * j for j in range(k)]
    cols[7][123] = np.nan
    got = cs.column_variances(cols, device=False)
    mat = np.stack(cols, axis=1)
    ref = np.empty(k)
    cs._variance_matrix_njit(mat, mat[0].astype(np.float64), ref)
    assert np.isnan(got[7]) and np.isnan(ref[7])
    ok = np.arange(k) != 7
    np.testing.assert_array_equal(got[ok], ref[ok])
    np.testing.assert_allclose(got[ok], [np.var(np.asarray(cols[j], dtype=np.float64)) for j in np.flatnonzero(ok)], rtol=1e-9)


def test_device_scan_of_loose_columns_matches_the_host_scan():
    """Finite flags, minima and maxima of loose float32 columns are the same from the device scan (rows uploaded, turned over on the card) and the host scan."""
    import pytest

    pytest.importorskip("cupy")
    rng = np.random.default_rng(6)
    cols = [rng.standard_normal(5000).astype(np.float32) for _ in range(37)]
    cols[4][10] = np.inf
    dev = cs._scan_device(cols, None)
    host = cs._scan_host(cols)
    for d, h in zip(dev, host):
        np.testing.assert_array_equal(d, h)
