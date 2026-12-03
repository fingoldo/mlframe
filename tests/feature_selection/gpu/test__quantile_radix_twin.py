"""Parity of ``discretization._quantile_radix_twin_gpu.quantile_edges_2d_radix_dev`` with the host ``_quantile_edges_2d_radix_njit`` (two seeds, ties and a skewed column included)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters.discretization import _quantile_radix as host
from mlframe.feature_selection.filters.discretization import _quantile_radix_twin_gpu as dev


def _cuda_ok() -> bool:
    """Return True when CuPy reports at least one CUDA device; any import or runtime error counts as unavailable."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")

QUANTILES = np.array([5.0, 25.0, 50.0, 75.0, 95.0])


@pytest.mark.parametrize("seed", [0, 1])
def test_quantile_edges_device_matches_host(seed):
    """Device radix quantile edges match the host ``_quantile_edges_2d_radix_njit`` to within 1e-9 on float32 columns with ties and a skewed tail."""
    rng = np.random.default_rng(seed)
    n_rows, n_cols = 1001, 7
    arr = rng.standard_normal((n_rows, n_cols)).astype(np.float32)
    arr[:, 2] = np.round(arr[:, 2] * 2.0)  # heavy ties
    arr[:, 4] = rng.exponential(size=n_rows).astype(np.float32) ** 3  # skewed tail
    ref = np.empty((QUANTILES.shape[0], n_cols), dtype=np.float64)  # Intentional float64: host reference edges
    host._quantile_edges_2d_radix_njit(np.ascontiguousarray(arr), QUANTILES, ref)
    got = dev.quantile_edges_2d_radix_dev(arr, QUANTILES, real="double").get()
    err = float(np.max(np.abs(got - ref)))
    print(f"seed={seed} max_abs_err={err:.3e}")
    assert err < 1e-9, err
