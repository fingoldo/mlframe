"""``mlframe._finite.all_finite``: the answer of ``bool(np.isfinite(a).all())`` without its array-sized boolean temporary."""

import tracemalloc

import numpy as np
import pandas as pd
import pytest

import mlframe._finite as fin
from mlframe._finite import all_finite


def _layouts(a: np.ndarray) -> "list[np.ndarray]":
    """``a`` in the layouts callers hand over: C order, Fortran order, a transpose, a strided column slice and a strided 1-D view."""
    out = [a]
    if a.ndim == 2:
        out += [np.asfortranarray(a), a.T, a[:, ::2], a[::3]]
    else:
        out += [a[::2], a[1::3]]
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(7,), (200_001,), (3000, 41), (100_000, 5)])
@pytest.mark.parametrize("bad", [None, np.nan, np.inf, -np.inf])
def test_matches_numpy(dtype: type, shape: tuple, bad: "float | None") -> None:
    """Every layout of a float array gets numpy's verdict, with a non-finite value at the start, middle or end of the array."""
    rng = np.random.default_rng(1)
    base = rng.standard_normal(shape).astype(dtype)
    positions = [None] if bad is None else [0, base.size // 2, base.size - 1]
    for pos in positions:
        a = base.copy()
        if pos is not None:
            a.flat[pos] = bad
        views = _layouts(a)
        assert len(views) >= 3
        for v in views:
            assert all_finite(v) is bool(np.isfinite(v).all())


def test_other_inputs_take_the_numpy_answer() -> None:
    """Integers and booleans are finite; empty arrays are finite; float16, scalars, lists and pandas objects get numpy's own verdict (per column for a DataFrame)."""
    assert all_finite(np.arange(5)) is True
    assert all_finite(np.array([True, False])) is True
    assert all_finite(np.empty((0, 3), dtype=np.float32)) is True
    assert all_finite(np.array([1.0, np.inf], dtype=np.float16)) is False
    assert all_finite(np.array([1.0, 2.0], dtype=np.float16)) is True
    assert all_finite(3.0) is True
    assert all_finite(float("nan")) is False
    assert all_finite([1.0, float("inf")]) is False
    assert all_finite(pd.Series([1.0, np.nan])) is False
    per_column = all_finite(pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, 1.0]}))
    assert per_column.tolist() == [True, False]


def test_long_array_takes_the_parallel_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    """An array longer than two chunks is answered by the parallel chunk scan, a short one by the serial scan."""
    calls = {"chunks": 0, "serial": 0}
    chunks, serial = fin._all_finite_chunks, fin._all_finite_serial

    def spy_chunks(v: np.ndarray) -> bool:
        """Count a parallel scan."""
        calls["chunks"] += 1
        return chunks(v)

    def spy_serial(v: np.ndarray) -> bool:
        """Count a serial scan."""
        calls["serial"] += 1
        return serial(v)

    monkeypatch.setattr(fin, "_all_finite_chunks", spy_chunks)
    monkeypatch.setattr(fin, "_all_finite_serial", spy_serial)
    a = np.ones((100_000, 5), dtype=np.float32)
    assert all_finite(a) is True
    a[-1, -1] = np.nan
    assert all_finite(np.asfortranarray(a)) is False
    assert calls == {"chunks": 2, "serial": 0}
    assert all_finite(np.ones(100, dtype=np.float64)) is True
    assert calls == {"chunks": 2, "serial": 1}


def test_no_boolean_temporary() -> None:
    """A 12 MB float32 block is checked without allocating the 12 MB boolean mask ``np.isfinite(a).all()`` builds."""
    a = np.ones((100_000, 123), dtype=np.float32)
    assert all_finite(a) is True  # compile outside the measured call
    tracemalloc.start()
    try:
        assert all_finite(a) is True
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20, peak
