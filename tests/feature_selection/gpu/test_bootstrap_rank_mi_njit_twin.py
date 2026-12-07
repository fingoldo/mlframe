"""Parity of the _bootstrap_rank_mi_njit device twin ``mi_of_hist`` against its host kernel, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._bootstrap_rank_mi_njit import _mi_of_hist
from mlframe.feature_selection.filters._bootstrap_rank_mi_njit_twin_gpu import mi_of_hist_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_mi_of_hist_device_matches_host(seed):
    """The device ``mi_of_hist_dev`` matches the host ``_mi_of_hist`` on a random 2-D histogram to a relative 1e-9."""
    rng = np.random.default_rng(seed)
    hist = rng.integers(0, 40, size=(9, 4)).astype(np.int64)
    m = int(hist.sum())
    host = float(_mi_of_hist(hist, m))
    dev = mi_of_hist_dev(hist, m)
    assert dev is not None
    err = abs(dev - host)
    print(f"mi_of_hist seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9 * max(1.0, abs(host))
