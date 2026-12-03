"""Parity of the _batch_mi_noise_gate_kernels device twin against its host function, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._batch_mi_noise_gate_kernels import _gate_from_mi_njit
from mlframe.feature_selection.filters._batch_mi_noise_gate_kernels_twin_gpu import gate_from_mi_dev

@pytest.mark.parametrize("seed", [0, 1])
def test_gate_from_mi_device_matches_host(seed):
    """``gate_from_mi_dev`` matches the host ``_gate_from_mi_njit`` within 1e-12 on random observed and permuted MI values, with some observed values zero."""
    rng = np.random.default_rng(seed)
    P, K = 200, 30
    om = rng.uniform(0.0, 0.3, K)
    om[::7] = 0.0
    pm = rng.uniform(0.0, 0.3, (P, K))
    host = _gate_from_mi_njit(om, pm, P, 3)
    dev = gate_from_mi_dev(om, pm, P, 3)
    assert dev is not None
    err = float(np.max(np.abs(dev - host)))
    print(f"gate_from_mi seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-12
