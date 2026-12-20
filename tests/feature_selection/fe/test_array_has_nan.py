"""``array_has_nan`` reads a contiguous float block as its flat memory on all cores and answers as ``np.isnan(arr).any()`` for every layout and dtype."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fast_host_finite as fho


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("where", [None, (0, 0), (-1, -1), (777, 3)])
def test_flat_scan_runs_and_matches_numpy(monkeypatch, order, dtype, where):
    """A contiguous block of at least one scan chunk goes through the flat kernel, NaN first, last or inside."""
    a = np.asarray(np.random.default_rng(1).standard_normal((40000, 9)), dtype=dtype, order=order)
    if where is not None:
        a[where] = np.nan
    calls = []
    real = fho._flat_has_nan_njit

    def _spy(v):
        """Record the flat view the kernel got."""
        calls.append((v.ndim, v.size))
        return real(v)

    monkeypatch.setattr(fho, "_flat_has_nan_njit", _spy)
    assert fho.array_has_nan(a) is bool(np.isnan(a).any())
    assert calls == [(1, a.size)]


def test_other_layouts_and_dtypes_take_the_tiled_numpy_path(monkeypatch):
    """A strided view, a float16 or a small array is answered by ``np.isnan`` in row tiles; an integer array has no NaN."""
    monkeypatch.setattr(fho, "_flat_has_nan_njit", lambda v: (_ for _ in ()).throw(AssertionError("flat kernel on a non-contiguous array")))
    a = np.random.default_rng(2).standard_normal((40000, 10)).astype(np.float32)
    a[123, 4] = np.nan
    assert fho.array_has_nan(a[:, ::2]) is True
    assert fho.array_has_nan(a[:, 1::2]) is False
    assert fho.array_has_nan(a.astype(np.float16)) is True
    assert fho.array_has_nan(a[:10]) is False
    assert fho.array_has_nan(np.arange(10)) is False
    assert fho.array_has_nan(np.empty((0, 3), dtype=np.float32)) is False
