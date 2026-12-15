"""``all_finite`` is ``cupy.isfinite(x).all(axis)`` in one reduction launch."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover - no device
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters._device_finite import all_finite


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.bool_])
@pytest.mark.parametrize("bad", [None, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("axis", [None, 0, 1])
def test_equals_isfinite_all(dtype, bad, axis):
    """Every element type, each kind of non-finite value, whole-array and per-axis."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((37, 5)).astype(dtype) if np.dtype(dtype).kind == "f" else rng.integers(0, 2, (37, 5)).astype(dtype)
    if bad is not None and np.dtype(dtype).kind == "f":
        x[11, 3] = bad
    d = cp.asarray(x)
    got = all_finite(cp, d, axis=axis)
    want = cp.isfinite(d).all(axis=axis)
    assert got.dtype == cp.bool_
    np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(want))


def test_empty_is_true():
    """No values: finite throughout."""
    assert bool(all_finite(cp, cp.empty((0,), dtype=cp.float32)))
    np.testing.assert_array_equal(cp.asnumpy(all_finite(cp, cp.empty((3, 0), dtype=cp.float64), axis=1)), [True, True, True])


def test_strided_view():
    """A transposed, sliced view reads its own values."""
    x = cp.asarray(np.random.default_rng(1).standard_normal((40, 30)).astype(np.float32))
    x[7, 20] = cp.nan
    v = x.T[::2]
    np.testing.assert_array_equal(cp.asnumpy(all_finite(cp, v, axis=1)), cp.asnumpy(cp.isfinite(v).all(axis=1)))


def test_out_receives_the_result():
    """``out`` (a slice of a longer flag vector) is written in place."""
    x = cp.asarray(np.random.default_rng(2).standard_normal((6, 50)).astype(np.float32))
    x[4, 9] = cp.inf
    flags = cp.zeros(10, dtype=cp.bool_)
    r = all_finite(cp, x, axis=1, out=flags[2:8])
    np.testing.assert_array_equal(cp.asnumpy(flags), [False, False, True, True, True, True, False, True, False, False])
    assert r.data.ptr == flags[2:8].data.ptr
