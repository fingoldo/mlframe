"""Device plug-in MI of a 3-D joint matches the host `_mi_x_pair_y_njit`, for two seeds and two table shapes."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._pid_decomposition import _mi_x_pair_y_njit
from mlframe.feature_selection.filters._pid_decomposition_twin_gpu import mi_x_pair_y_gpu


@pytest.mark.parametrize("seed,shape", [(0, (4, 5, 3)), (1, (8, 8, 4))])
def test_mi_x_pair_y_device_matches_host(seed, shape):
    """Device plug-in MI of a 3-D joint equals the host _mi_x_pair_y_njit to 1e-9."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    joint = rng.integers(0, 40, size=shape).astype(np.float64)
    host = float(_mi_x_pair_y_njit(joint))
    dev = mi_x_pair_y_gpu(joint)
    assert dev is not None
    err = abs(host - dev)
    assert err < 1e-9, f"abs error {err}"
