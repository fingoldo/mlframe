"""Device constant-column scan equals the host ``_float_is_constant_kernel`` on constant, NaN-padded, and varying columns, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._mrmr_degenerate import _float_is_constant_kernel
from mlframe.feature_selection.filters._mrmr_degenerate_twin_gpu import float_is_constant_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_constant_scan_device_matches_host(seed):
    """Device constant-column scan matches the host decision on constant, NaN, inf and varied columns, counting mismatches."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    const = np.full(5000, 3.25)
    const[::7] = np.nan
    varied = np.full(5000, 3.25)
    varied[1234] = 3.2500001
    inf_col = np.array([np.inf, np.inf, -np.inf, np.inf])
    cases = [const, varied, inf_col, np.full(100, np.nan), rng.standard_normal(500), np.zeros(300) * np.where(rng.random(300) < 0.5, -1.0, 1.0)]
    mismatches = 0
    for x in cases:
        host = bool(_float_is_constant_kernel(x))
        dev = float_is_constant_dev(x)
        assert dev is not None
        mismatches += int(host != dev)
    print(f"seed {seed} mismatches {mismatches} max abs error {float(mismatches)}")
    assert mismatches == 0
