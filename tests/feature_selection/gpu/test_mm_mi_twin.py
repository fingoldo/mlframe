"""Device Miller-Madow plug-in MI matches the host ``_mm_mi`` on two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._grouped_agg_heldout_uplift import _mm_mi
from mlframe.feature_selection.filters._mm_mi_twin_gpu import mm_mi_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_mm_mi_device_matches_host(seed):
    """Device mm MI on random categorical codes matches the host _mm_mi within the absolute error checked below."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    n, k, ky = 5000, 12, 4
    codes = rng.integers(0, k, n).astype(np.int64)
    y = np.where(rng.random(n) < 0.6, codes % ky, rng.integers(0, ky, n)).astype(np.int64)
    host = _mm_mi(codes, k, y, ky)
    dev = mm_mi_dev(codes, k, y, ky)
    assert dev is not None
    max_err = abs(float(host) - float(dev))
    print(f"seed {seed} mm_mi host {host:.12f} dev {dev:.12f} max abs error {max_err}")
    assert max_err < 1e-12
