"""Parity of the _composite_group_agg_fe device twin ``composite_residuals`` against its host kernel, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._composite_group_agg_fe import _composite_residuals_kernel
from mlframe.feature_selection.filters._composite_group_agg_fe_twin_gpu import composite_residuals_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_composite_residuals_device_matches_host(seed):
    """Device composite residuals match the host per-group loop on random grouped values."""
    rng = np.random.default_rng(seed)
    n, K = 5000, 12
    x = rng.standard_normal(n) * 4.0
    inverse = rng.integers(0, K, n).astype(np.int64)
    mean_u = rng.standard_normal(K)
    std_u = rng.uniform(0.5, 2.0, K)
    denom_u = rng.standard_normal(K)
    z_h = np.zeros(n)
    r_h = np.zeros(n)
    _composite_residuals_kernel(x, inverse, mean_u, std_u, denom_u, z_h, r_h)
    z_d, r_d = composite_residuals_dev(x, inverse, mean_u, std_u, denom_u)
    assert z_d is not None
    err = max(float(np.max(np.abs(z_d - z_h))), float(np.max(np.abs(r_d - r_h))))
    print(f"composite_residuals seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9
