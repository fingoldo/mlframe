"""Parity of ``_wavelet_basis_fe_twin_gpu.x_codes_dev`` with the host ``_wavelet_basis_fe._x_codes`` (continuous and low-cardinality columns, two seeds)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _wavelet_basis_fe as host
from mlframe.feature_selection.filters import _wavelet_basis_fe_twin_gpu as dev


def _cuda_ok() -> bool:
    """True when CuPy reports at least one CUDA device; False if the query raises."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_x_codes_continuous_device_matches_host(seed):
    """``x_codes_dev`` returns the same integer codes as the host ``_x_codes`` on a continuous normal column."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=20000)
    got = dev.x_codes_dev(v, nbins=10).get()
    ref = host._x_codes(v, nbins=10)
    assert np.array_equal(got, ref.astype(np.int64))


def test_x_codes_low_cardinality_device_matches_host():
    """``x_codes_dev`` returns the same integer codes as the host ``_x_codes`` on a column with four distinct values."""
    v = np.random.default_rng(0).integers(0, 4, size=500).astype(np.float64) * 2.0
    got = dev.x_codes_dev(v, nbins=10).get()
    ref = host._x_codes(v, nbins=10)
    assert np.array_equal(got, ref.astype(np.int64))
