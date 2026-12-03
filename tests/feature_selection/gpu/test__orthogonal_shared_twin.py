"""Device non-finite fill matches the host `mean_fill_nonfinite`, for two seeds and two sizes."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._orthogonal_shared import mean_fill_nonfinite
from mlframe.feature_selection.filters._orthogonal_shared_twin_gpu import mean_fill_nonfinite_gpu


@pytest.mark.parametrize("seed,n", [(0, 10000), (1, 777)])
def test_mean_fill_device_matches_host(seed, n):
    """``mean_fill_nonfinite_gpu`` fills the NaN and inf entries the same way as the host ``mean_fill_nonfinite``, within 1e-5."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n) * 5.0 + 2.0
    x[::9] = np.nan
    x[::13] = np.inf
    host = x.copy()
    mean_fill_nonfinite(host)
    dev = mean_fill_nonfinite_gpu(x)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    assert max_err < 1e-5, f"max abs error {max_err}"
