"""Device row bit-pack equals the host `_bitpack_rows_njit` exactly, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._missingness_fe import _bitpack_rows_njit
from mlframe.feature_selection.filters._missingness_fe_twin_gpu import bitpack_rows_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_bitpack_device_matches_host(seed):
    """Device row bit-pack equals the host _bitpack_rows_njit output exactly."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    arr = rng.random((20000, 9)) < 0.3
    host = _bitpack_rows_njit(arr)
    dev = bitpack_rows_dev(arr)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} max abs error {max_err}")
    assert np.array_equal(host, dev)
