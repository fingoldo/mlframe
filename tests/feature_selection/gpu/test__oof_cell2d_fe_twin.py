"""Device 2-D cell ids match the host `_cells` exactly, including non-finite rows, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._oof_cell2d_fe import _cells, _edges
from mlframe.feature_selection.filters._oof_cell2d_fe_twin_gpu import cells_gpu


@pytest.mark.parametrize("seed", [0, 1])
def test_cells_device_matches_host(seed):
    """Device 2-D cell ids and the non-finite row count equal the host _cells exactly."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    n = 20000
    a = rng.standard_normal(n)
    b = rng.standard_normal(n) * 3.0
    a[::31] = np.nan
    b[::47] = np.inf
    ea = _edges(a)
    eb = _edges(b)
    hc, hn = _cells(a, b, ea, eb)
    dev = cells_gpu(a, b, ea, eb)
    assert dev is not None
    dc, dn = dev
    assert int(hn) == int(dn)
    max_err = int(np.max(np.abs(hc - dc)))
    assert max_err == 0, f"max abs error {max_err}"
