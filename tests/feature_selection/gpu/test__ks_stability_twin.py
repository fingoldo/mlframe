"""Device two-sample KS statistic equals `scipy.stats.ks_2samp`, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from scipy.stats import ks_2samp

from mlframe.feature_selection.filters._ks_stability_twin_gpu import ks_statistic_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_ks_statistic_device_matches_scipy(seed):
    """Device two-sample KS statistic equals the scipy.stats.ks_2samp statistic to 1e-12."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(3000)
    b = rng.standard_normal(2500) + 0.2
    host = float(ks_2samp(a, b).statistic)
    dev = ks_statistic_dev(a, b)
    assert dev is not None
    max_err = abs(host - dev)
    print(f"seed {seed} max abs error {max_err}")
    assert max_err < 1e-12
