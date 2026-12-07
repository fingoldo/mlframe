"""Parity of ``_safe_scale_twin_gpu`` with the host ``_safe_scale`` guards (device vs host, two seeds plus degenerate columns)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _safe_scale as host
from mlframe.feature_selection.filters import _safe_scale_twin_gpu as dev


def _cuda_ok() -> bool:
    """Return True when CuPy reports at least one CUDA device; any import or runtime error counts as unavailable."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_standardise_device_matches_host(seed):
    """Device column standardisation matches the host ``standardise`` on mixed-scale columns, with a constant column, to within 1e-9."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(5000, 12)) * np.array([1.0, 1e-13, 1e3] + [1.0] * 9)
    X[:, 5] = 3.0  # constant column: degenerate, must come back as zeros
    got = dev.standardise_dev(X, axis=0)
    ref = host.standardise(X, axis=0)
    err = float(np.max(np.abs(got.get() - ref)))
    assert err < 1e-9, err


@pytest.mark.parametrize("seed", [0, 1])
def test_unit_interval_device_matches_host(seed):
    """Device unit-interval scaling matches the host ``unit_interval`` to within 1e-12."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=20000) * 10.0
    got = dev.unit_interval_dev(v)
    ref = host.unit_interval(v)
    err = float(np.max(np.abs(got.get() - ref)))
    assert err < 1e-12, err


def test_unit_interval_degenerate_returns_zeros():
    """A constant vector maps to all zeros on the device."""
    v = np.full(100, 2.5)
    got = dev.unit_interval_dev(v)
    assert np.array_equal(got.get(), np.zeros(100))
