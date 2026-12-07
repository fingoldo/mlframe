"""Parity of the _bur_term device twin ``mi_pair`` against its host kernel, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._bur_term import _mi_pair_njit
from mlframe.feature_selection.filters._bur_term_twin_gpu import mi_pair_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_mi_pair_device_matches_host(seed):
    """Device pairwise MI of two random discrete columns matches the njit host _mi_pair_njit."""
    rng = np.random.default_rng(seed)
    n, kx, ky = 5000, 4, 6
    x = rng.integers(0, kx, n).astype(np.int64)
    y = rng.integers(0, ky, n).astype(np.int64)
    host = float(_mi_pair_njit(x, y, kx, ky))
    dev = mi_pair_dev(x, y, kx, ky)
    assert dev is not None
    err = abs(dev - host)
    print(f"mi_pair seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9 * max(1.0, abs(host))
