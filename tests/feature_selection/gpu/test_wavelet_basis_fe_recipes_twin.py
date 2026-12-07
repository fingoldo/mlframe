"""Parity of ``_wavelet_basis_fe_recipes_twin_gpu.heldout_r2_dev`` with the host ``_heldout_r2`` (two seeds plus a degenerate target)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _wavelet_basis_fe_recipes as host
from mlframe.feature_selection.filters import _wavelet_basis_fe_recipes_twin_gpu as dev


def _cuda_ok() -> bool:
    """Return True when CuPy reports at least one CUDA device; any import or runtime error counts as unavailable."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_heldout_r2_device_matches_host(seed):
    """Device held-out R^2 matches the host ``_heldout_r2`` to within 1e-4."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=3000)
    y = 0.7 * v + rng.normal(size=3000)
    got = dev.heldout_r2_dev(v, y)
    ref = host._heldout_r2(v, y)
    assert abs(got - ref) < 1e-4, (got, ref)


def test_heldout_r2_constant_target_is_zero():
    """A constant target gives a device held-out R^2 of exactly 0.0."""
    v = np.random.default_rng(0).normal(size=300)
    assert dev.heldout_r2_dev(v, np.ones(300)) == 0.0
