"""Device modular transforms match the host ``apply_modular`` for every op, including a large timestamp column and non-finite rows."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._periodic_fe import apply_modular
from mlframe.feature_selection.filters._periodic_fe_twin_gpu import apply_modular_gpu


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("op", ["mod", "sin", "cos", "parity"])
@pytest.mark.parametrize("seed", [0, 1])
def test_modular_device_matches_host(op, seed):
    """The device ``apply_modular_gpu`` matches the host ``apply_modular`` for the given op, on large timestamps with NaN and inf rows, to 1e-5."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    x = 1.6e9 + rng.uniform(-1e6, 1e6, 20000)
    x[::97] = np.nan
    x[::101] = np.inf
    host = apply_modular(x, 7.0, op)
    dev = apply_modular_gpu(x, 7.0, op)
    assert dev is not None
    max_err = float(np.max(np.abs(host.astype(np.float64) - dev.astype(np.float64))))
    assert max_err < 1e-5, f"max abs error {max_err}"
