"""Device per-column histograms equal ``column_histograms`` exactly (integer counts)."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._mrmr_artifact_entropy import column_histograms
from mlframe.feature_selection.filters._mrmr_artifact_entropy_twin_gpu import column_histograms_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def test_histograms_device_match_host_exactly():
    """The device ``column_histograms_dev`` returns integer histograms identical to the host ``column_histograms`` for a subset of columns."""
    _needs_gpu()
    rng = np.random.default_rng(11)
    data = rng.integers(0, 16, size=(20000, 40)).astype(np.int32)
    cols = [3, 0, 17, 39, 22]
    host = column_histograms(data, cols, 16)
    dev = column_histograms_dev(data, cols, 16)
    assert dev is not None
    assert np.array_equal(host, dev)
    print("max abs error", float(np.max(np.abs(host - dev))))
    assert float(np.max(np.abs(host - dev))) == 0.0
