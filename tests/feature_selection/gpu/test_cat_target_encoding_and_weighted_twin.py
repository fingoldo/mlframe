"""Parity of the _cat_target_encoding_and_weighted device twin ``cell_sum_cnt`` against its host kernel, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._cat_target_encoding_and_weighted import _cell_sum_cnt_njit
from mlframe.feature_selection.filters._cat_target_encoding_and_weighted_twin_gpu import cell_sum_cnt_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_cell_sum_cnt_device_matches_host(seed):
    """Device ``cell_sum_cnt`` matches the host ``_cell_sum_cnt_njit`` sums and counts to within 1e-9 relative to the largest sum."""
    rng = np.random.default_rng(seed)
    n, U = 6000, 25
    classes = rng.integers(0, U, n).astype(np.int64)
    y = rng.standard_normal(n)
    hs, hc = _cell_sum_cnt_njit(classes, y, U)
    ds, dc = cell_sum_cnt_dev(classes, y, U)
    assert ds is not None
    err = max(float(np.max(np.abs(ds - hs))), float(np.max(np.abs(dc - hc))))
    print(f"cell_sum_cnt seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9 * max(1.0, float(np.max(np.abs(hs))))
