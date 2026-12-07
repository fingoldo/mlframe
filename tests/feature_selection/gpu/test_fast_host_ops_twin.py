"""Exact parity of ``_fast_host_ops_twin_gpu.searchsorted_right_dev`` against ``np.searchsorted(..., side="right")``."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fast_host_ops_twin_gpu import _cuda_available, searchsorted_right_dev

pytestmark = pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")


@pytest.mark.parametrize("real,dt", [("double", np.float64), ("float", np.float32)])
@pytest.mark.parametrize("seed", [0, 1])
def test_device_matches_host(seed, real, dt):
    """Device searchsorted (side right) equals np.searchsorted exactly, for double and float, including NaN and tied edges."""
    rng = np.random.default_rng(seed)
    edges = np.sort(rng.standard_normal(9)).astype(dt)
    x = rng.standard_normal(10000).astype(dt)
    x[::311] = edges[3]
    x[::413] = np.nan
    host = np.searchsorted(edges, x, side="right")
    dev = np.asarray(searchsorted_right_dev(edges, x, real).get())
    mism = int(np.count_nonzero(dev != host))
    print(f"searchsorted real={real} seed={seed} mismatches={mism} max_abs={int(np.max(np.abs(dev - host)))}")
    assert mism == 0
