"""Device densify-and-relevance matches the host ``_densify_and_relevance_fused`` (plain MI) on two seeds, for the MI and the written dense codes."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters.info_theory._batch_kernels_densify import _densify_and_relevance_fused
from mlframe.feature_selection.filters.info_theory._batch_kernels_densify_twin_gpu import densify_and_relevance_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_densify_and_relevance_device_matches_host(seed):
    """Device densify-and-relevance matches the host ``_densify_and_relevance_fused`` on the plug-in MI and the written dense codes."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    n, L, K_x, K_y, F, k = 20000, 40, 6, 4, 3, 1
    col = rng.integers(0, L, n).astype(np.int32)
    lookup = rng.integers(0, K_x, L).astype(np.int32)
    classes_y = np.where(rng.random(n) < 0.5, lookup[col] % K_y, rng.integers(0, K_y, n)).astype(np.int32)
    dense_host = np.zeros((n, F), dtype=np.int32)
    freqs_dense = np.zeros((F, K_x), dtype=np.float64)
    dc = lookup[col]
    freqs_dense[k] = np.bincount(dc, minlength=K_x) / n
    freqs_y = np.bincount(classes_y, minlength=K_y) / n
    host = float(_densify_and_relevance_fused(False, col, lookup, dense_host, k, freqs_dense, K_x, classes_y, freqs_y, np.int32))
    out = densify_and_relevance_dev(col, lookup, freqs_dense[k], K_x, classes_y, freqs_y)
    assert out is not None
    dev, dense_dev = out
    assert np.array_equal(dense_dev, dense_host[:, k])
    max_err = abs(host - dev)
    print(f"seed {seed} host {host:.12f} dev {dev:.12f} max abs error {max_err}")
    assert max_err < 1e-12
