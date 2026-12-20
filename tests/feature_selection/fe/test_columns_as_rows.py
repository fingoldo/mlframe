"""``columns_as_rows`` equals ``np.ascontiguousarray(arr[:, idx].T, dtype=dtype)`` for every index kind and layout, and takes the tiled transpose where it applies."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fast_host_ops as H


def _ref(arr, idx, dtype=None):
    """The numpy expression the helper replaces."""
    return np.ascontiguousarray(arr[:, idx].T, dtype=dtype if dtype is not None else arr.dtype)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.float32, np.float64])
@pytest.mark.parametrize(
    "idx",
    [
        np.arange(10, 90),  # a run
        np.array([3, 1, 77, 5, 5, 60, 2, 99, 40, 41, 42]),  # scattered, unsorted, repeated
        np.array([-1, -5, 0, 7, 8, 9, 10, 11, 12]),  # negative
        slice(4, 70),
        slice(0, 100, 3),  # a step: numpy
        np.zeros(100, dtype=bool) | (np.arange(100) % 7 == 0),  # a mask: numpy
        np.array([5, 6]),  # too few: numpy
    ],
)
def test_same_array_as_numpy(dtype, idx):
    """Values, dtype, shape and C order of the numpy expression."""
    arr = np.random.default_rng(0).integers(-50, 50, (3000, 100)).astype(dtype)
    got = H.columns_as_rows(arr, idx)
    want = _ref(arr, idx)
    assert got.dtype == want.dtype and got.flags.c_contiguous and np.array_equal(got, want)


def test_cast_and_layouts():
    """A cast to int32, an F-ordered and a strided source give the numpy result."""
    base = np.random.default_rng(1).integers(0, 20, (4000, 64)).astype(np.int8)
    idx = np.array([1, 9, 2, 30, 31, 32, 40, 63, 0, 5])
    assert np.array_equal(H.columns_as_rows(base, idx, np.int32), _ref(base, idx, np.int32))
    for arr in (np.asfortranarray(base), base[::2]):
        assert np.array_equal(H.columns_as_rows(arr, idx), _ref(arr, idx))


def test_out_of_range_raises_numpy_error():
    """An index past the last column raises numpy's IndexError."""
    with pytest.raises(IndexError):
        H.columns_as_rows(np.zeros((5000, 20), dtype=np.float32), np.arange(15, 30))


def test_tiled_kernels_ran(monkeypatch):
    """A run of a C-contiguous matrix takes the run kernel, a scattered index the tiled one."""
    calls: list = []
    for name in ("_tiled_transpose_run_njit", "_tiled_transpose_inner"):
        real = getattr(H, name)

        def _spy(*a, _real=real, _name=name):
            """The real kernel, its name kept."""
            calls.append(_name)
            return _real(*a)

        monkeypatch.setattr(H, name, _spy)
    arr = np.random.default_rng(2).standard_normal((10000, 200)).astype(np.float32)  # 9 columns x 10000 rows clear the 65536-cell floor
    H.columns_as_rows(arr, slice(10, 60))
    H.columns_as_rows(arr, np.array([3, 100, 7, 150, 9, 11, 13, 190, 2]))
    H.columns_as_rows(arr, np.arange(20, 40))
    assert calls == ["_tiled_transpose_run_njit", "_tiled_transpose_inner", "_tiled_transpose_run_njit"]
