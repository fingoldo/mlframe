"""Device RBF Gram matrix matches the host ``_rbf_gram`` for univariate and multivariate blocks, with Silverman's bandwidth and an explicit one."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._renyi_alpha import _rbf_gram
from mlframe.feature_selection.filters._renyi_alpha_twin_gpu import rbf_gram_gpu


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("seed,n,d", [(0, 300, 1), (1, 400, 3)])
def test_rbf_gram_device_matches_host(seed, n, d):
    """Device RBF Gram matrix matches the host ``_rbf_gram`` to within 1e-9, for univariate and multivariate data, with Silverman and explicit bandwidths."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d)) * 4.0 + 1000.0
    for sigma in (None, 2.5):
        host = _rbf_gram(x, sigma)
        dev = rbf_gram_gpu(x, sigma)
        assert dev is not None
        assert dev.shape == (n, n)
        max_err = float(np.max(np.abs(host - dev)))
        assert max_err < 1e-9, f"max abs error {max_err} (sigma={sigma})"
