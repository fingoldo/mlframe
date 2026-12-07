"""Device Ledoit-Wolf fit matches the host ``ledoit_wolf_fit`` on the location, covariance, precision and shrinkage."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._ledoit_wolf import ledoit_wolf_fit
from mlframe.feature_selection.filters._ledoit_wolf_twin_gpu import ledoit_wolf_fit_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("n,p", [(500, 5), (2000, 12), (300, 1)])
def test_ledoit_wolf_device_matches_host(n, p):
    """The device ``ledoit_wolf_fit_dev`` matches the host ``ledoit_wolf_fit`` on location, covariance and precision to 1e-8, and on shrinkage to 1e-9."""
    _needs_gpu()
    rng = np.random.default_rng(n + p)
    X = rng.standard_normal((n, p)) @ rng.standard_normal((p, p)) + 3.0
    host = ledoit_wolf_fit(X)
    dev = ledoit_wolf_fit_dev(X)
    assert dev is not None
    max_err = max(float(np.max(np.abs(a - b))) for a, b in zip(host[:3], dev[:3]))
    print(f"max abs error {max_err}")
    assert max_err < 1e-8, f"max abs error {max_err}"
    assert abs(host[3] - dev[3]) < 1e-9
