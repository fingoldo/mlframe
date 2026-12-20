"""``rows_of_columns`` equals ``np.stack`` for strided frame columns, contiguous columns and mixes of both."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._fast_host_ops import rows_of_columns


def _cols(frame):
    """The frame's columns as numpy views."""
    return [frame[c].to_numpy() for c in frame.columns]


def test_strided_frame_columns_equal_stack():
    """Columns of a frame built from a 2-D array without a copy (strided views of one matrix)."""
    m = np.random.default_rng(0).standard_normal((3000, 40)).astype(np.float32)
    cols = _cols(pd.DataFrame(m, copy=False))
    got = rows_of_columns(cols)
    assert got.flags.c_contiguous and got.dtype == np.float32
    assert np.array_equal(got, np.stack(cols))


def test_subset_and_reordered_strided_columns_equal_stack():
    """A reordered subset of the strided columns."""
    m = np.random.default_rng(1).standard_normal((2500, 64)).astype(np.float32)
    cols = _cols(pd.DataFrame(m, copy=False))
    pick = [cols[i] for i in (50, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20)]
    assert np.array_equal(rows_of_columns(pick), np.stack(pick))


def test_mixed_contiguous_and_strided_and_few_columns():
    """Contiguous columns, strided columns, a run too short for the tiled copy, and a dtype promotion."""
    rng = np.random.default_rng(2)
    m = rng.standard_normal((1800, 20)).astype(np.float32)
    strided = _cols(pd.DataFrame(m, copy=False))
    flat = [rng.standard_normal(1800).astype(np.float32) for _ in range(5)]
    mixed = strided[:10] + flat + strided[12:14]
    assert np.array_equal(rows_of_columns(mixed), np.stack(mixed))
    assert np.array_equal(rows_of_columns(strided[:3]), np.stack(strided[:3]))
    wide = [*strided[:9], flat[0].astype(np.float64)]
    got = rows_of_columns(wide)
    assert got.dtype == np.float64 and np.array_equal(got, np.stack(wide))


def test_dtype_casts_the_strided_views_in_the_tiled_transpose(monkeypatch):
    """A float ``dtype`` takes the strided views of a float64, int64, int32 or uint8 frame matrix through the tiled transpose, cast as copied: the values of
    ``np.stack`` of ``np.asarray(c, dtype)`` (NaN, an overflow to inf, a subnormal that flushes) and the tiled kernel ran."""
    from mlframe.feature_selection.filters import _fast_host_ops as H

    ran: list = []
    real = H._tiled_transpose_run_njit
    monkeypatch.setattr(H, "_tiled_transpose_run_njit", lambda *a: ran.append(1) or real(*a))
    rng = np.random.default_rng(4)
    for src in (np.float64, np.int64, np.int32, np.uint8):
        m = (rng.standard_normal((2100, 30)) * 100).astype(src) if src != np.uint8 else rng.integers(0, 255, (2100, 30)).astype(np.uint8)
        if src == np.float64:
            m[::7, 2], m[3, 4], m[5, 6] = np.nan, 1e300, 1e-320
        cols = _cols(pd.DataFrame(m, copy=False))
        ran.clear()
        with np.errstate(over="ignore"):
            want = np.stack([np.asarray(c, dtype=np.float32) for c in cols])
        got = rows_of_columns(cols, dtype=np.float32)
        assert ran, f"the tiled transpose did not run for {src.__name__}"
        assert got.dtype == np.float32 and got.flags.c_contiguous
        assert np.array_equal(got, want, equal_nan=True)


def test_dtype_with_mixed_columns_and_an_integer_target():
    """Contiguous columns of other dtypes and a bool column are cast one by one; an integer target is cast as numpy casts (no tiled cast path)."""
    rng = np.random.default_rng(5)
    m = rng.standard_normal((900, 12))
    strided = _cols(pd.DataFrame(m, copy=False))
    mixed = [*strided[:9], rng.integers(0, 9, 900), rng.random(900) < 0.5, rng.standard_normal(900).astype(np.float32)]
    assert np.array_equal(rows_of_columns(mixed, dtype=np.float32), np.stack([np.asarray(c, dtype=np.float32) for c in mixed]))
    ints = [rng.integers(-5, 5, 900) for _ in range(3)]
    got = rows_of_columns(ints, dtype=np.int16)
    assert got.dtype == np.int16 and np.array_equal(got, np.stack([c.astype(np.int16) for c in ints]))
