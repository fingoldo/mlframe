"""Parity of the _analytic_mi_null device twin ``occupied_bins_per_col`` against its host kernel, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._analytic_mi_null import _occupied_bins_per_col
from mlframe.feature_selection.filters._analytic_mi_null_twin_gpu import occupied_bins_per_col_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_occupied_bins_device_matches_host(seed):
    """Device occupied-bin counts per column match the host _occupied_bins_per_col exactly."""
    rng = np.random.default_rng(seed)
    disc = rng.integers(-1, 11, size=(3000, 15)).astype(np.int64)
    host = np.asarray(_occupied_bins_per_col(disc, 4), dtype=np.int64)
    dev = occupied_bins_per_col_dev(disc, 4)
    assert dev is not None
    err = int(np.max(np.abs(dev - host)))
    print(f"occupied_bins seed={seed} max_abs_err={err}")
    assert err == 0
