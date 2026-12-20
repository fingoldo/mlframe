"""The range guard of the batched MI reads a device code array's min and max from one launch and one read, equal to cupy's min and max for every integer code type."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _code_range_gpu as R
from mlframe.feature_selection.filters import _fe_batched_mi_guards as G


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("shape", [(1,), (33,), (100000,), (3000, 70)])
def test_range_equals_cupy_min_max(dtype, shape):
    """Random codes with the type's extremes planted: the one-launch range is cupy's (min, max)."""
    rng = np.random.default_rng(int(np.prod(shape)))
    info = np.iinfo(dtype)
    host = rng.integers(max(info.min, -50), min(info.max, 90), shape).astype(dtype)
    if host.size > 2:
        host.flat[host.size // 2] = info.min
        host.flat[host.size // 3] = info.max
    a = cp.asarray(host)
    assert R.code_range(cp, a) == (int(host.min()), int(host.max()))


def test_declines_what_it_does_not_take():
    """A float array, a strided view and an empty array are declined with ``None``."""
    a = cp.arange(20, dtype=cp.int32).reshape(4, 5)
    assert R.code_range(cp, a.astype(cp.float32)) is None
    assert R.code_range(cp, a[:, ::2]) is None
    assert R.code_range(cp, a[:0]) is None
    assert R.code_range(cp, a.ravel()[1:]) is None  # 4 bytes past an aligned start


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int64])
def test_tails_shorter_than_a_vector_are_read(dtype):
    """Lengths that leave 1 to 15 codes after the last 16-byte load: the extremes planted in the tail are found."""
    for total in (17, 31, 100003):
        host = np.zeros(total, dtype=dtype)
        host[-1], host[-2] = 9, -7
        assert R.code_range(cp, cp.asarray(host)) == (-7, 9)


def test_the_guard_uses_one_launch_and_still_raises(monkeypatch):
    """The guard reads the range through ``code_range`` (no cupy min / max) and raises on a negative or too large code; a strided array takes cupy's reductions."""
    calls = []
    real = R.code_range
    monkeypatch.setattr(R, "code_range", lambda *a: (calls.append(1), real(*a))[1])
    ok = cp.asarray(np.array([0, 3, 2, 1], dtype=np.int8))
    G._assert_codes_in_range(ok, 4, "x")
    with pytest.raises(ValueError, match="negative"):
        G._assert_codes_in_range(cp.asarray(np.array([0, -1], dtype=np.int16)), 4, "x")
    with pytest.raises(ValueError, match="out of range"):
        G._assert_codes_in_range(cp.asarray(np.array([0, 4], dtype=np.int64)), 4, "x")
    assert calls == [1, 1, 1]
    with pytest.raises(ValueError, match="out of range"):
        G._assert_codes_in_range(cp.asarray(np.array([[0, 9], [1, 1]], dtype=np.int32))[:, ::2].T, 1, "x")
