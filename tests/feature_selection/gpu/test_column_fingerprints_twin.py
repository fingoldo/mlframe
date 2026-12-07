"""Device column fingerprints equal the host ``column_fingerprints``, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


from mlframe.feature_selection.filters._column_fingerprints_twin_gpu import column_fingerprints_dev
from mlframe.feature_selection.filters._numba_utils_root_decision import column_fingerprints


@pytest.mark.parametrize("seed", [0, 1])
def test_fingerprints_device_matches_host(seed):
    """Device column fingerprints match the host ``column_fingerprints`` exactly, and identical columns get identical fingerprints."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    bits = rng.integers(-(2**62), 2**62, size=(3000, 37), dtype=np.int64)
    bits[:, 5] = bits[:, 4]
    host = column_fingerprints(bits)
    dev = column_fingerprints_dev(bits)
    assert dev is not None
    err = max(abs(int(a) - int(b)) for a, b in zip(host.ravel().tolist(), dev.ravel().tolist()))
    print(f"seed {seed} max abs error {err}")
    assert err == 0
    assert np.array_equal(dev[4], dev[5])
