"""Device pair t statistics match the host `_score_pairs` on binned codes, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip the calling test unless cupy is importable and a usable CUDA device is present."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._pair_residual_screen import _score_pairs
from mlframe.feature_selection.filters._pair_residual_screen_twin_gpu import score_pairs_gpu


@pytest.mark.parametrize("seed", [0, 1])
def test_score_pairs_device_matches_host(seed):
    """Device pair residual scores match the host _score_pairs over all pairs of random binned features."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    p, n, nb = 6, 4000, 4
    Q = rng.integers(0, nb, size=(p, n)).astype(np.int64)
    resid = rng.standard_normal(n) + 0.3 * Q[0]
    even = rng.random(n) < 0.5
    pairs = np.array([(a, b) for a in range(p) for b in range(a + 1, p)], dtype=np.int64)
    host = _score_pairs(Q, resid, even, pairs, nb, 1.0)
    dev = score_pairs_gpu(Q, resid, even, pairs, nb, 1.0)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    assert max_err < 1e-6 * max(1.0, float(np.max(np.abs(host)))), f"max abs error {max_err}"
