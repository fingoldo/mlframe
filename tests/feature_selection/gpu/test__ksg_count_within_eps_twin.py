"""Device band counts equal the host `_ksg._count_within_eps`, with ties and zero radii, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


from mlframe.feature_selection.filters._ksg import _count_within_eps
from mlframe.feature_selection.filters._ksg_count_within_eps_twin_gpu import count_within_eps_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_count_within_eps_device_matches_host(seed):
    """Device epsilon-band counts match the host ``_count_within_eps`` exactly, including tied values and zero radii."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    arr = np.round(rng.standard_normal(5000), 2)
    eps = np.abs(rng.standard_normal(5000)) * 0.05
    eps[:50] = 0.0
    host = _count_within_eps(arr, eps)
    dev = count_within_eps_dev(arr, eps)
    assert dev is not None
    max_err = float(np.max(np.abs(host.astype(np.float64) - dev.astype(np.float64))))
    print(f"seed {seed} max abs error {max_err}")
    assert max_err == 0.0
