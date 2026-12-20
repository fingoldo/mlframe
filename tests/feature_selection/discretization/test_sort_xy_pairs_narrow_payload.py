"""The narrow-payload pair sort gives the wide pair sort's arrays (values, sign of zero, labels and their dtype) and is the route ``sort_xy`` takes for float32 columns."""

import numpy as np
import pytest

from mlframe.feature_selection.filters.discretization import _quantile_radix as Q


def _cases(rng):
    """Continuous, three-valued, constant, infinite-valued and short float32 columns (zeros of both signs mapped to +0.0, as ``sort_xy`` passes them)."""
    for n, kind in ((100000, "normal"), (5000, "few"), (4097, "constant"), (70001, "infinite"), (9000, "normal")):
        x = rng.standard_normal(n).astype(np.float32)
        if kind == "few":
            x = np.round(x * 3).astype(np.float32)
        elif kind == "constant":
            x[:] = -0.0
        elif kind == "infinite":
            x[::3] = np.inf
            x[1::5] = -np.inf
        yield x + np.float32(0.0)


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.int8, np.uint8])
def test_narrow_sort_equals_wide_sort(dtype):
    """Every array of the narrow sort equals the wide sort's, the label dtype kept, for labels in 0..255 of several dtypes."""
    rng = np.random.default_rng(0)
    for x in _cases(rng):
        y = rng.integers(0, 3 if dtype == np.int8 else 200, x.shape[0]).astype(dtype)
        wide = Q._sort_xy_pairs_f32_njit(x, y)
        narrow = Q._sort_xy_pairs_f32_narrow_njit(x, y)
        assert narrow[1].dtype == y.dtype
        assert np.array_equal(wide[0], narrow[0]) and np.array_equal(np.signbit(wide[0]), np.signbit(narrow[0]))
        assert np.array_equal(wide[1], narrow[1])


@pytest.mark.parametrize("bad", [-1, 256, 10**6])
def test_label_outside_a_byte_sorts_through_the_wide_kernel(bad):
    """A label outside 0..255 (checked in the key pass) gives the wide sort's arrays."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal(20000).astype(np.float32)
    y = rng.integers(0, 2, x.shape[0]).astype(np.int64)
    y[7] = bad
    wide = Q._sort_xy_pairs_f32_njit(x, y)
    narrow = Q._sort_xy_pairs_f32_narrow_njit(x, y)
    assert np.array_equal(wide[0], narrow[0]) and np.array_equal(wide[1], narrow[1])


def test_sort_xy_routes_float32_pairs_to_the_narrow_kernel(monkeypatch):
    """``sort_xy`` of a float32 column with integer labels runs the narrow kernel (and gives the wide kernel's arrays)."""
    calls = []
    real = Q._sort_xy_pairs_f32_narrow_njit

    def spy(x, y):
        """The narrow kernel, noting the length of each column it sorts."""
        calls.append(x.shape[0])
        return real(x, y)

    monkeypatch.setattr(Q, "_sort_xy_pairs_f32_narrow_njit", spy)
    rng = np.random.default_rng(2)
    x = rng.standard_normal(10000).astype(np.float32)
    y = rng.integers(0, 2, x.shape[0]).astype(np.int64)
    got = Q.sort_xy(x, y)
    assert calls == [10000]
    ref = Q._sort_xy_pairs_f32_njit(x + np.float32(0.0), y)
    assert np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])
