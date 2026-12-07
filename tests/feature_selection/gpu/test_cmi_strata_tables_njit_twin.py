"""Parity of the _cmi_strata_tables_njit device twin ``stratum_margins`` against its host kernel, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._cmi_strata_tables_njit import _stratum_margins
from mlframe.feature_selection.filters._cmi_strata_tables_njit_twin_gpu import stratum_margins_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_stratum_margins_device_matches_host(seed):
    """Device stratum margins equal the host _stratum_margins exactly."""
    rng = np.random.default_rng(seed)
    n, nS, nX, nY = 5000, 7, 4, 3
    x = rng.integers(0, nX, n).astype(np.int64)
    y = rng.integers(0, nY, n).astype(np.int64)
    s = rng.integers(0, nS, n).astype(np.int64)
    hr, hc = _stratum_margins(x, y, s, nS, nX, nY)
    dr, dc = stratum_margins_dev(x, y, s, nS, nX, nY)
    assert dr is not None
    err = max(int(np.max(np.abs(dr - hr))), int(np.max(np.abs(dc - hc))))
    print(f"stratum_margins seed={seed} max_abs_err={err}")
    assert err == 0
