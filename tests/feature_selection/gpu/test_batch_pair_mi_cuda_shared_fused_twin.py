"""Parity of the _batch_pair_mi_cuda_shared_fused device twin against its host function, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._batch_pair_mi_cuda_shared_fused import _col_min_max_pass
from mlframe.feature_selection.filters._batch_pair_mi_cuda_shared_fused_twin_gpu import col_min_max_dev

@pytest.mark.parametrize("seed", [0, 1])
def test_col_min_max_device_matches_host(seed):
    """Device per-column min and max of an int64 matrix match the host _col_min_max_pass results exactly."""
    rng = np.random.default_rng(seed)
    f = rng.integers(-50, 200, size=(9000, 13)).astype(np.int64)
    lo = np.zeros(13, dtype=np.int64)
    hi = np.zeros(13, dtype=np.int64)
    _col_min_max_pass(f, lo, hi)
    dev = col_min_max_dev(f)
    assert dev is not None
    err = int(max(np.max(np.abs(dev[0] - lo)), np.max(np.abs(dev[1] - hi))))
    print(f"col_min_max seed={seed} max_abs_err={err}")
    assert err == 0
