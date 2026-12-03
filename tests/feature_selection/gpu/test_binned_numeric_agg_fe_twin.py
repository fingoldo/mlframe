"""Parity of the _binned_numeric_agg_fe device twin ``centered_moments`` against its host kernel, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._binned_numeric_agg_fe import _centered_moments_njit
from mlframe.feature_selection.filters._binned_numeric_agg_fe_twin_gpu import centered_moments_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_centered_moments_device_matches_host(seed):
    """``centered_moments_dev`` matches the host ``_centered_moments_njit`` within a relative 1e-9 on a gamma sample shifted by 1e3."""
    rng = np.random.default_rng(seed)
    v = rng.gamma(2.0, 3.0, 6000) + 1e3
    host = np.array(_centered_moments_njit(v), dtype=np.float64)
    dev = np.array(centered_moments_dev(v), dtype=np.float64)
    assert dev is not None
    err = float(np.max(np.abs(dev - host) / np.maximum(1.0, np.abs(host))))
    print(f"centered_moments seed={seed} max_rel_err={err:.3e}")
    assert err <= 1e-9
