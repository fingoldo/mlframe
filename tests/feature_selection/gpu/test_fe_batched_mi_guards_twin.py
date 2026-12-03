"""Exact parity of ``_fe_batched_mi_guards_twin_gpu.code_range_dev`` against numpy min and max."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_batched_mi_guards_twin_gpu import _cuda_available, code_range_dev

pytestmark = pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_device_matches_host(seed):
    """Device min and max of the integer code array match numpy's ``min`` and ``max`` exactly."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(-5, 40, 100003).astype(np.int64)
    lo, hi = code_range_dev(codes)
    print(f"code_range seed={seed} lo={lo} hi={hi} max_abs={max(abs(lo - int(codes.min())), abs(hi - int(codes.max())))}")
    assert lo == int(codes.min()) and hi == int(codes.max())
