"""Parity of ``_fe_usability_signal_twin_gpu.abs_pearson_dev`` against the host ``abs_pearson``."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_usability_signal import abs_pearson
from mlframe.feature_selection.filters._fe_usability_signal_twin_gpu import _cuda_available, abs_pearson_dev

pytestmark = pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")


@pytest.mark.parametrize("real,tol", [("double", 1e-10), ("float", 1e-5)])
@pytest.mark.parametrize("seed", [0, 1])
def test_device_matches_host(seed, real, tol):
    """Device absolute Pearson correlation matches the host abs_pearson within the precision tolerance, with a NaN in the target."""
    rng = np.random.default_rng(seed)
    n = 5000
    y = rng.standard_normal(n)
    v = 0.6 * y + rng.standard_t(3, n)
    y[::97] = np.nan
    host = abs_pearson(y, v)
    dev = abs_pearson_dev(y, v, real)
    err = abs(dev - host)
    print(f"abs_pearson real={real} seed={seed} max_abs={err:.3e}")
    assert err < tol, err
