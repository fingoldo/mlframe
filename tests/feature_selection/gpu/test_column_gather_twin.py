"""Parity of the column gather device twin against the host gather, with row padding, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters._column_gather import gather_columns_cm
from mlframe.feature_selection.filters._column_gather_twin_gpu import gather_columns_cm_dev


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_gather_columns_device_matches_host(seed, dtype):
    """``gather_columns_cm_dev`` returns exactly the host ``gather_columns_cm`` array for each dtype, with padded rows and repeated column indices."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 200, size=(1001, 9)).astype(dtype)
    cols = np.array([8, 0, 3, 3, 5], dtype=np.int64)
    host = gather_columns_cm(data, cols, pad_to=64, dtype=dtype)
    dev = gather_columns_cm_dev(data, cols, pad_to=64, dtype=dtype)
    assert dev is not None
    assert dev.shape == host.shape
    assert np.array_equal(dev, host)
