"""Parity of the conditional MI device twin against the host njit plug-in, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._cmi_perm_stop import _cmi_plugin_njit
from mlframe.feature_selection.filters._cmi_perm_stop_twin_gpu import cmi_plugin_dev


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("kx,ky,kz", [(3, 4, 5), (8, 2, 13), (1, 6, 1)])
def test_cmi_plugin_device_matches_host(seed, kx, ky, kz):
    """Device conditional MI plug-in for three random discrete variables matches the njit host _cmi_plugin_njit within a relative tolerance of 1e-9."""
    rng = np.random.default_rng(seed)
    n = 4000
    x = rng.integers(0, kx, n).astype(np.int64)
    y = rng.integers(0, ky, n).astype(np.int64)
    z = rng.integers(0, kz, n).astype(np.int64)
    host = float(_cmi_plugin_njit(x, y, z, kx, ky, kz))
    dev = cmi_plugin_dev(x, y, z, kx, ky, kz)
    assert dev is not None
    assert abs(dev - host) <= 1e-9 * max(1.0, abs(host)), (dev, host)
