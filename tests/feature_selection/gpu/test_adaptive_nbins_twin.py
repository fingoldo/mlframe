"""Device quantile and uniform inner edges match the host ``_edges_from_quantiles`` and ``_edges_from_uniform`` on two seeds, for a continuous column."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._adaptive_nbins import _edges_from_quantiles, _edges_from_uniform
from mlframe.feature_selection.filters._adaptive_nbins_twin_gpu import quantile_edges_dev, uniform_edges_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_quantile_and_uniform_edges_device_match_host(seed):
    """The device quantile and uniform bin edges match the host ``_edges_from_quantiles`` and ``_edges_from_uniform`` in shape and value (to 1e-12)."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    x = rng.standard_t(df=3, size=5001)
    n_bins = 10
    for name, host_fn, dev_fn in (("quantile", _edges_from_quantiles, quantile_edges_dev), ("uniform", _edges_from_uniform, uniform_edges_dev)):
        host = np.asarray(host_fn(x.copy(), n_bins), dtype=np.float64)
        dev = dev_fn(x, n_bins)
        assert dev is not None
        assert dev.shape == host.shape, (name, dev.shape, host.shape)
        max_err = float(np.max(np.abs(dev - host)))
        print(f"seed {seed} {name} edges {host.size} max abs error {max_err}")
        assert max_err < 1e-12
