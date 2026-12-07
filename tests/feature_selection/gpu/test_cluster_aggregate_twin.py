"""Parity of the _cluster_aggregate device twin against its host function, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._cluster_aggregate import _apply_method_nonlinear
from mlframe.feature_selection.filters._cluster_aggregate_twin_gpu import apply_method_nonlinear_dev

@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("method", ["median", "signed_max_abs", "signed_l2_sum"])
def test_apply_method_nonlinear_device_matches_host(seed, method):
    """The device ``apply_method_nonlinear_dev`` matches the host ``_apply_method_nonlinear`` to 1e-12 for each non-linear method."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((4000, 7))
    Z[3, 2] = 0.0
    host = np.asarray(_apply_method_nonlinear(Z, method), dtype=np.float64)
    dev = apply_method_nonlinear_dev(Z, method)
    assert dev is not None
    err = float(np.max(np.abs(dev - host)))
    print(f"apply_method_nonlinear[{method}] seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-12
