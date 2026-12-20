"""``device_sort(..., in_place=True)`` sorts the caller's temporary in place (no copy) with the result of ``cupy.sort``, and the packed-key sorts use it."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _device_sort_safe as sort_safe


@pytest.mark.parametrize("dtype", [np.uint64, np.float32, np.int64])
@pytest.mark.parametrize("n", [1, 1000, 2_270_000])
def test_in_place_sort_returns_the_input_sorted_like_cupy_sort(monkeypatch, dtype, n):
    """The array handed in comes back, sorted; its values are those of ``cupy.sort`` of the same input (the torch route is held off to reach the library route)."""
    monkeypatch.setattr(sort_safe, "_torch_route", lambda *_a, **_k: None)
    rng = np.random.default_rng(n)
    host = (rng.integers(0, 1 << 62, n) if dtype != np.float32 else rng.standard_normal(n)).astype(dtype)
    want = cp.sort(cp.asarray(host))
    a = cp.asarray(host)
    got = sort_safe.device_sort(a, in_place=True)
    assert got is a
    assert cp.array_equal(got, want)


def test_default_keeps_the_input():
    """Without ``in_place`` the input is left as it was."""
    a = cp.asarray(np.array([3, 1, 2], dtype=np.int64))
    out = sort_safe.device_sort(a)
    assert out is not a and a.tolist() == [3, 1, 2] and out.tolist() == [1, 2, 3]


def test_packed_keys_are_sorted_in_place(monkeypatch):
    """``packed_f32_sorted_keys`` asks for the in-place sort of its key temporary, and the keys come back ascending."""
    calls = []
    real = sort_safe.device_sort

    def spy(a, axis=-1, in_place=False, **kw):
        """Record the ``in_place`` flag of each call."""
        calls.append(in_place)
        return real(a, axis, in_place, **kw)

    monkeypatch.setattr(sort_safe, "device_sort", spy)
    xd = cp.asarray(np.random.default_rng(0).standard_normal((7, 3001)).astype(np.float32))
    keys, _row_bits = sort_safe.packed_f32_sorted_keys(cp, xd)
    assert calls == [True]
    assert bool((keys[1:] >= keys[:-1]).all())
