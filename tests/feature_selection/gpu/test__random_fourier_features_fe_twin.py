"""Device random-Fourier expansion matches the host ``_apply_rff_params`` on frozen projections, for two seeds and several widths."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._random_fourier_features_fe import _apply_rff_params
from mlframe.feature_selection.filters._random_fourier_features_fe_twin_gpu import apply_rff_params_gpu


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("seed,n,p,m", [(0, 3000, 4, 16), (1, 1500, 2, 33)])
def test_rff_apply_device_matches_host(seed, n, p, m):
    """Device random Fourier feature application matches the host _apply_rff_params on random inputs."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    W = rng.standard_normal((p, m))
    b = rng.uniform(0.0, 2.0 * np.pi, m)
    bandwidth = 1.3
    host = _apply_rff_params(X, W, b, bandwidth)
    dev = apply_rff_params_gpu(X, W, b, bandwidth)
    assert dev is not None
    assert dev.shape == (n, m)
    max_err = float(np.max(np.abs(host - dev)))
    assert max_err < 1e-5, f"max abs error {max_err}"
