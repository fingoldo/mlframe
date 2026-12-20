"""An unweighted ``resident_bincount`` counts with one increment a key (no broadcast array of ones, no fill launch) and equals ``cupy.bincount`` for every count type it takes."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters import _resident_bincount as R


@pytest.mark.parametrize("dtype", [None, np.int32, np.uint32, np.uint64, np.float32, np.float64, np.float16])
@pytest.mark.parametrize("key_dtype", [np.int32, np.int64])
def test_counts_equal_cupy_bincount(dtype, key_dtype):
    """Every count type (float16 through the scatter route; int64 counts are not taken by either), int32 and int64 keys, bins never hit included."""
    rng = np.random.default_rng(3)
    x = cp.asarray(rng.integers(0, 50, 20000).astype(key_dtype))
    got = R.resident_bincount(cp, x, 60, dtype=dtype)
    want = cp.bincount(x, minlength=60)
    assert got.dtype == (np.dtype(np.int32) if dtype is None else np.dtype(dtype))
    np.testing.assert_array_equal(cp.asnumpy(got).astype(np.int64), cp.asnumpy(want))


def test_no_array_of_ones_is_built(monkeypatch):
    """The count kernel runs instead of ``scatter_add`` for an atomic type; another type keeps ``scatter_add``."""
    import cupyx

    scattered = []
    real = cupyx.scatter_add
    monkeypatch.setattr(cupyx, "scatter_add", lambda *a, **k: (scattered.append(1), real(*a, **k))[1])
    R.resident_bincount(cp, cp.arange(10, dtype=cp.int32) % 3, 3)
    assert scattered == []
    R.resident_bincount(cp, cp.arange(10, dtype=cp.int32) % 3, 3, dtype=cp.float16)  # no atomic increment for half precision: the scatter route
    assert scattered == [1]
