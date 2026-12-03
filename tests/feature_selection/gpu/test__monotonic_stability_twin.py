"""Device batched Spearman correlations equal the host `_spearman_corr_batch`, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._monotonic_stability import _spearman_corr_batch
from mlframe.feature_selection.filters._monotonic_stability_twin_gpu import spearman_corr_batch_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_spearman_batch_device_matches_host(seed):
    """``spearman_corr_batch_dev`` equals the host ``_spearman_corr_batch`` within 1e-9 on a batch of columns that includes a constant one."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    n = 5000
    y = rng.standard_normal(n)
    X = np.column_stack([y + rng.standard_normal(n), rng.standard_normal(n), np.exp(y), np.ones(n)])
    host = _spearman_corr_batch(X, y)
    dev = spearman_corr_batch_dev(X, y)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} max abs error {max_err}")
    assert max_err < 1e-9
