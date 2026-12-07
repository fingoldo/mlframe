"""Device column gather equals the host ``_gather_code_columns``, for two seeds and two code dtypes."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


from mlframe.feature_selection.filters._gather_code_columns_twin_gpu import gather_code_columns_dev
from mlframe.feature_selection.filters.discretization._null_binner import _gather_code_columns


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("dtype", [np.int8, np.int16])
def test_gather_device_matches_host(seed, dtype):
    """Device column gather matches the host ``_gather_code_columns`` exactly for int8 and int16 code tables."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    table = rng.integers(0, 100, size=(40, 3001)).astype(dtype)
    slots = rng.integers(0, 40, size=17).astype(np.int64)
    host = np.empty((slots.size, table.shape[1]), dtype=dtype)
    _gather_code_columns(table, slots, host)
    dev = gather_code_columns_dev(table, slots, np.empty_like(host))
    assert dev is not None
    err = int(np.max(np.abs(host.astype(np.int64) - dev.astype(np.int64))))
    print(f"seed {seed} dtype {np.dtype(dtype).name} max abs error {err}")
    assert err == 0
