"""Device segmented SSE over a batch of knots equals the host `_segmented_sse`, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._hinge_basis_fe import _segmented_sse
from mlframe.feature_selection.filters._hinge_basis_fe_twin_gpu import segmented_sse_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_segmented_sse_device_matches_host(seed):
    """Device segmented SSE over 25 knots matches the host ``_segmented_sse`` to within relative error 1e-8."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, 4000)
    y = np.where(x > 0.5, 2.0 * (x - 0.5), 0.0) + 0.1 * rng.standard_normal(4000)
    taus = np.linspace(-1.5, 1.5, 25)
    dev = segmented_sse_dev(x, y, taus)
    assert dev is not None
    host = np.array([_segmented_sse(x, y, float(t)) for t in taus])
    max_err = float(np.max(np.abs(host - dev) / np.maximum(1.0, np.abs(host))))
    print(f"seed {seed} max rel error {max_err}")
    assert max_err < 1e-8
