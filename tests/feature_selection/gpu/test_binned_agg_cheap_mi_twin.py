"""Parity of the joint-count plug-in MI device twin against the host njit kernel, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._binned_agg_cheap_mi import _mi_from_joint_counts
from mlframe.feature_selection.filters._binned_agg_cheap_mi_twin_gpu import mi_from_joint_counts_dev


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("shape", [(5, 5), (10, 3), (2, 17)])
def test_mi_from_joint_counts_device_matches_host(seed, shape):
    """Device joint-count MI matches the host _mi_from_joint_counts to a relative 1e-9."""
    rng = np.random.default_rng(seed)
    hxy = rng.integers(0, 30, size=shape).astype(np.int64)
    hxy[0, 0] = 0
    hx = hxy.sum(axis=1)
    hy = hxy.sum(axis=0)
    n = int(hxy.sum())
    host = float(_mi_from_joint_counts(hxy, hx, hy, n))
    dev = mi_from_joint_counts_dev(hxy, hx, hy, n)
    assert dev is not None
    assert abs(dev - host) <= 1e-9 * max(1.0, abs(host)), (dev, host)
