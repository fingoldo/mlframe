"""Parity of ``_fe_dominant_candidate_twin_gpu.entropy_and_bias_dev`` against the host ``_entropy_and_bias``."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_dominant_candidate import _N_BINS, _entropy_and_bias
from mlframe.feature_selection.filters._fe_dominant_candidate_twin_gpu import _cuda_available, entropy_and_bias_dev

pytestmark = pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")


@pytest.mark.parametrize("real,tol", [("double", 1e-12), ("float", 1e-5)])
@pytest.mark.parametrize("seed", [0, 1])
def test_device_matches_host(seed, real, tol):
    """``entropy_and_bias_dev`` matches the host ``_entropy_and_bias`` on integer codes, within the tolerance of its precision (``double`` or ``float``)."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 7, 30000).astype(np.int64)
    codes[codes == 3] = 6
    h_host, b_host = _entropy_and_bias(codes)
    h_dev, b_dev = entropy_and_bias_dev(codes, _N_BINS, real)
    err = max(abs(h_dev - h_host), abs(b_dev - b_host))
    print(f"entropy_and_bias real={real} seed={seed} max_abs={err:.3e}")
    assert err < tol, err
