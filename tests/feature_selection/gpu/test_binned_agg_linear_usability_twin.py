"""Parity of the _binned_agg_linear_usability device twin ``standardise`` against its host kernel, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._binned_agg_linear_usability import _standardise_kernel
from mlframe.feature_selection.filters._binned_agg_linear_usability_twin_gpu import standardise_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_standardise_device_matches_host(seed):
    """Device ``standardise`` matches the host ``_standardise_kernel`` to within 1e-9 on a column containing NaN and inf."""
    rng = np.random.default_rng(seed)
    col = rng.standard_normal(4000) * 3.0 + 7.0
    col[5] = np.nan
    col[9] = np.inf
    host = np.zeros_like(col)
    _standardise_kernel(col, host)
    dev = standardise_dev(col)
    assert dev is not None
    err = float(np.max(np.abs(dev - host)))
    print(f"standardise seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9
