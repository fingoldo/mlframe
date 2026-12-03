"""Device plug-in MI equals the host ``_plugin_mi``, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_operand_floor import _plugin_mi
from mlframe.feature_selection.filters._plugin_mi_twin_gpu import plugin_mi_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_plugin_mi_device_matches_host(seed):
    """Device plug-in MI matches the host ``_plugin_mi`` to within 1e-9 on partly correlated integer codes."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    n_x, n_y, n = 12, 5, 20000
    cx = rng.integers(0, n_x, n).astype(np.int16)
    cy = rng.integers(0, n_y, n).astype(np.int8)
    cy = np.where(rng.random(n) < 0.3, cx % n_y, cy).astype(np.int8)
    host = _plugin_mi(cx.astype(np.int64), cy.astype(np.int64), n_x, n_y)
    dev = plugin_mi_dev(cx, cy, n_x, n_y)
    assert dev is not None
    err = abs(host - dev)
    print(f"seed {seed} host {host:.12f} device {dev:.12f} max abs error {err:.3e}")
    assert err < 1e-9
