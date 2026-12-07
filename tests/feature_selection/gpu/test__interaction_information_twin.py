"""Device marginal MI and occupied-bin count equal the host `_marginal_mi_codes`, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._interaction_information import _marginal_mi_codes
from mlframe.feature_selection.filters._interaction_information_twin_gpu import marginal_mi_codes_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_marginal_mi_device_matches_host(seed):
    """The device ``marginal_mi_codes_dev`` returns the same MI (to 1e-10) and occupied-bin count as the host ``_marginal_mi_codes``."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    n, kx, ky = 20000, 12, 4
    x = rng.integers(0, kx, n).astype(np.int64)
    y = np.where(rng.random(n) < 0.5, x % ky, rng.integers(0, ky, n)).astype(np.int64)
    host_mi, host_occ = _marginal_mi_codes(x, y, kx, ky, 1.0 / n)
    dev = marginal_mi_codes_dev(x, y, kx, ky, 1.0 / n)
    assert dev is not None
    dev_mi, dev_occ = dev
    max_err = abs(host_mi - dev_mi)
    print(f"seed {seed} max abs error {max_err}")
    assert host_occ == dev_occ
    assert max_err < 1e-10
