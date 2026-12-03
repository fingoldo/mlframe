"""Parity of the _cat_kway_materialize device twin against its host function, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._cat_kway_materialize import _scatter_factorize_lookup
from mlframe.feature_selection.filters._cat_kway_materialize_twin_gpu import scatter_factorize_lookup_dev

@pytest.mark.parametrize("seed", [0, 1])
def test_scatter_factorize_lookup_device_matches_host(seed):
    """Device scatter-factorize lookup equals the host _scatter_factorize_lookup exactly."""
    rng = np.random.default_rng(seed)
    n, na, nb = 8000, 6, 5
    f = np.stack([rng.integers(0, na, n), rng.integers(0, nb, n), rng.integers(0, 3, n), rng.integers(0, 2, n)], axis=1).astype(np.int64)
    code = f[:, 0] + f[:, 1] * na
    cmap = rng.integers(0, 9, na * nb).astype(np.int64)
    cls = cmap[code]
    host = _scatter_factorize_lookup(f, 0, 1, na, nb, cls)
    dev = scatter_factorize_lookup_dev(f, 0, 1, na, nb, cls)
    assert dev is not None
    err = int(np.max(np.abs(dev - host)))
    print(f"scatter_factorize_lookup seed={seed} max_abs_err={err}")
    assert err == 0
