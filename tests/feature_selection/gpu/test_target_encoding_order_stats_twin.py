"""Parity of ``_target_encoding_order_stats_twin_gpu.global_order_stats_dev`` with the host ``global_order_stats`` (two seeds)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _target_encoding_order_stats as host
from mlframe.feature_selection.filters import _target_encoding_order_stats_twin_gpu as dev

STATS = ("median", "trimmed_mean", "q10", "q90", "iqr", "min", "max")


def _cuda_ok() -> bool:
    """Return True when CuPy reports at least one CUDA device; any import or runtime error counts as unavailable."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_global_order_stats_device_matches_host(seed):
    """Device global order statistics match the host ``global_order_stats`` for every name in ``STATS`` to within 1e-9."""
    rng = np.random.default_rng(seed)
    y = rng.standard_t(df=3, size=10001) * 5.0
    got = dev.global_order_stats_dev(y, STATS)
    ref = host.global_order_stats(y, STATS)
    assert set(got) == set(ref)
    err = max(abs(got[k] - ref[k]) for k in ref)
    assert err < 1e-9, err
