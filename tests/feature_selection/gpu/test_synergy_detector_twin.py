"""Parity of ``_synergy_detector_twin_gpu.two_way_margins_dev`` with the host ``_two_way_margins`` (two seeds, non-cubic table)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _synergy_detector as host
from mlframe.feature_selection.filters import _synergy_detector_twin_gpu as dev


def _cuda_ok() -> bool:
    """Return True when cupy reports at least one CUDA device, False on any error."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_two_way_margins_device_matches_host(seed):
    """Device two-way margins match the host _two_way_margins to 1e-9 on a non-cubic table."""
    rng = np.random.default_rng(seed)
    ka, kb, kt = 5, 3, 4
    tab = rng.integers(0, 50, size=ka * kb * kt).astype(np.float64)
    got = dev.two_way_margins_dev(tab, ka, kb, kt)
    ref = host._two_way_margins(tab, ka, kb, kt)
    err = max(float(np.max(np.abs(g - r))) for g, r in zip(got, ref))
    assert err < 1e-9, err
