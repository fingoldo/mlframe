"""Parity of ``_device_power_twin_gpu.small_power_dev`` against ``small_power`` on numpy (the host form)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._device_power import small_power
from mlframe.feature_selection.filters._device_power_twin_gpu import _cuda_available, small_power_dev

pytestmark = pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")


@pytest.mark.parametrize("real,tol", [("double", 1e-12), ("float", 1e-5)])
@pytest.mark.parametrize("p", [2, 3, -1, -2, -3, 0.5])
@pytest.mark.parametrize("seed", [0, 1])
def test_device_matches_host(seed, p, real, tol):
    """The device ``small_power_dev`` matches the host ``small_power`` for a given exponent ``p``, with relative error below ``tol``."""
    rng = np.random.default_rng(seed)
    dt = np.float64 if real == "double" else np.float32
    x = (rng.standard_normal(20000) * 3).astype(dt) + dt(0.0)
    x = np.where(np.abs(x) < 0.05, 0.5, x).astype(dt)
    if p != int(p):
        x = np.abs(x)  # a fractional power of a negative value is NaN on both sides
    host = np.asarray(small_power(np, x, p), dtype=np.float64)
    dev = np.asarray(small_power_dev(x, p, real).get()).astype(np.float64)
    rel = float(np.max(np.abs(dev - host) / np.maximum(1.0, np.abs(host))))
    print(f"small_power real={real} p={p} seed={seed} max_rel_err={rel:.3e}")
    assert rel < tol, rel
