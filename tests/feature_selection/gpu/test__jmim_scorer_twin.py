"""Device JMIM score equals the host `jmim_score` for one and several selected columns, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._jmim_scorer import jmim_score
from mlframe.feature_selection.filters._jmim_scorer_twin_gpu import jmim_score_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_jmim_device_matches_host(seed):
    """Device JMIM score matches the host jmim_score on seeded discrete features and a selected set."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    n = 30000
    y = rng.integers(0, 3, n).astype(np.int64)
    x = ((y + rng.integers(0, 4, n)) % 6).astype(np.int64)
    sel = [rng.integers(0, 5, n).astype(np.int64), ((y * 2 + rng.integers(0, 2, n)) % 4).astype(np.int64)]
    nb_sel = [5, 4]
    host = jmim_score(x, sel, y, 6, nb_sel, 3)
    dev = jmim_score_dev(x, sel, y, 6, nb_sel, 3)
    assert dev is not None
    max_err = abs(host - dev)
    print(f"seed {seed} max abs error {max_err}")
    assert max_err < 1e-10
