"""Device relative uplift matches the host ``relative_uplift_array``, including the NaN cells for a zero, negative or non-finite baseline."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._relative_uplift import relative_uplift_array
from mlframe.feature_selection.filters._relative_uplift_twin_gpu import relative_uplift_array_gpu


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_relative_uplift_device_matches_host(seed):
    """Device relative uplift matches the host relative_uplift_array, including the NaN positions, to 1e-5."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    n = 5000
    e = rng.random(n)
    b = rng.random(n)
    b[::7] = 0.0
    b[::11] = -0.5
    b[::13] = np.nan
    host = relative_uplift_array(e, b)
    dev = relative_uplift_array_gpu(e, b)
    assert dev is not None
    assert np.array_equal(np.isnan(host), np.isnan(dev))
    ok = ~np.isnan(host)
    max_err = float(np.max(np.abs(host[ok] - dev[ok])))
    assert max_err < 1e-5, f"max abs error {max_err}"
