"""Parity of ``_unary_credit_stats_twin_gpu.robust_scaled_dev`` with the host ``robust_scaled`` (two seeds, heavy tail included)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _unary_credit_stats as host
from mlframe.feature_selection.filters import _unary_credit_stats_twin_gpu as dev


def _cuda_ok() -> bool:
    """Return True when cupy reports at least one CUDA device; False on any import or runtime error."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_robust_scaled_device_matches_host(seed):
    """The device ``robust_scaled_dev`` matches the host ``robust_scaled`` to 1e-9 on a heavy-tailed Student-t sample."""
    rng = np.random.default_rng(seed)
    x = rng.standard_t(df=2, size=8001) * 4.0 + 1.5
    got = dev.robust_scaled_dev(x).get()
    ref = host.robust_scaled(x)
    err = float(np.max(np.abs(got - ref)))
    assert err < 1e-9, err
