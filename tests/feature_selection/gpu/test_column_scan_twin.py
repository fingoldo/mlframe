"""Parity of the per-column finite scan device twin against the host njit kernel, with non-finite entries, on two seeds and both float types."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._column_scan import _scan_matrix_njit
from mlframe.feature_selection.filters._column_scan_twin_gpu import scan_matrix_dev


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scan_matrix_device_matches_host(seed, dtype):
    """The device per-column finite scan matches the host ``_scan_matrix_njit`` on flags and finite min/max, with NaN, inf and an all-NaN column present."""
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((5000, 7)).astype(dtype)
    m[10, 2] = np.nan
    m[77, 5] = np.inf
    m[:, 6] = np.nan
    k = m.shape[1]
    ok_h = np.zeros(k, dtype=np.bool_)
    lo_h = np.zeros(k)
    hi_h = np.zeros(k)
    _scan_matrix_njit(m, ok_h, lo_h, hi_h)
    res = scan_matrix_dev(m)
    assert res is not None
    ok_d, lo_d, hi_d = res
    assert np.array_equal(ok_d, ok_h)
    fin = np.isfinite(lo_h)
    assert np.array_equal(np.isfinite(lo_d), fin)
    assert np.max(np.abs(lo_d[fin] - lo_h[fin])) <= 1e-6
    assert np.max(np.abs(hi_d[fin] - hi_h[fin])) <= 1e-6
