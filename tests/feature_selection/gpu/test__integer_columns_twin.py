"""Device integer-column verdict equals the host `is_integer_col`, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._integer_columns import is_integer_col
from mlframe.feature_selection.filters._integer_columns_twin_gpu import is_integer_col_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_integer_verdict_device_matches_host(seed):
    """``is_integer_col_dev`` returns the same verdict as the host ``is_integer_col`` on an integer-valued and a continuous column, both with NaNs."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    ints = rng.integers(-5, 50, 5000).astype(np.float64)
    ints[::97] = np.nan
    floats = rng.standard_normal(5000)
    floats[::101] = np.nan
    for x in (ints, floats):
        host = is_integer_col(x)
        dev = is_integer_col_dev(x)
        assert dev is not None
        print(f"seed {seed} host {host} device {dev} max abs error {abs(int(host) - int(dev))}")
        assert host == dev
