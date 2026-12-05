"""Parity of the _conditional_gate_kernels device twin ``gate_mask`` against its host kernel, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._conditional_gate_kernels import _gate_mask_grid_njit
from mlframe.feature_selection.filters._conditional_gate_kernels_twin_gpu import gate_mask_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_gate_mask_device_matches_host(seed):
    """Device gate mask matches the host grid kernel, including the NaN positions, to 1e-12."""
    rng = np.random.default_rng(seed)
    n = 3000
    cv = rng.standard_normal(n)
    av = rng.standard_normal(n)
    av[7] = np.nan
    taus = np.linspace(-1.5, 1.5, 9)
    host = _gate_mask_grid_njit(cv, av, taus)
    dev = gate_mask_dev(cv, av, taus)
    assert dev is not None
    diff = np.abs(dev - host)
    err = float(np.nanmax(np.where(np.isnan(dev) & np.isnan(host), 0.0, diff)))
    assert np.array_equal(np.isnan(dev), np.isnan(host))
    print(f"gate_mask seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-12
