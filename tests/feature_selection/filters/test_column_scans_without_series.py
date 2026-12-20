"""The stages that walk every column of a frame read dtypes and values from the columns' backing arrays, without the Series ``X[c]`` builds (67 us a call with an
arrow-string column index; about 20 such walks per fit made 219000 calls on a 10000-column frame).

Each test computes the stage's answer once on a mixed-dtype frame, then again with ``DataFrame.__getitem__`` counting calls: the answer must not change, and a numeric
frame must not be read through ``__getitem__`` at all.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._fe_frame_ops import fe_column_array, fe_column_dtype


def _mixed_frame(n: int = 300) -> pd.DataFrame:
    """Float32, float64 (with and without NaN), integer, bool, categorical, nullable, object and timedelta columns."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "f32": rng.standard_normal(n).astype(np.float32),
            "f64": rng.standard_normal(n),
            "f64_nan": np.where(rng.random(n) < 0.1, np.nan, rng.standard_normal(n)),
            "i64": rng.integers(0, 1000, n),
            "i8": rng.integers(0, 3, n).astype(np.int8),
            "b": rng.random(n) < 0.5,
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], n)),
            "nullable": pd.array(np.where(rng.random(n) < 0.2, None, rng.integers(0, 50, n)), dtype="Int64"),
            "obj": rng.choice(["x", "yy", "zzz"], n).astype(object),
            "td": pd.to_timedelta(rng.integers(0, 5, n), unit="s"),
        }
    )


def _numeric_frame(n: int = 200, k: int = 12) -> pd.DataFrame:
    """``k`` float32 columns."""
    rng = np.random.default_rng(1)
    return pd.DataFrame({f"c{j}": rng.standard_normal(n).astype(np.float32) for j in range(k)})


@pytest.fixture
def getitem_calls(monkeypatch):
    """Counts ``DataFrame.__getitem__`` calls made while the test body runs."""
    calls = []
    orig = pd.DataFrame.__getitem__

    def counting(self, key):
        """Record the key, then read the column."""
        calls.append(key)
        return orig(self, key)

    monkeypatch.setattr(pd.DataFrame, "__getitem__", counting)
    return calls


def test_column_dtype_and_array_match_the_series():
    """The dtype and the backing array agree with ``X[c]`` for every kind of column; an absent column raises ``KeyError``."""
    X = _mixed_frame()
    for c in X.columns:
        assert fe_column_dtype(X, c) == X[c].dtype
        arr = fe_column_array(X, c)
        assert len(arr) == len(X)
        assert arr.dtype == X[c].dtype
    with pytest.raises(KeyError):
        fe_column_dtype(X, "absent")


def test_duplicate_names_fall_back_to_the_frame_lookup():
    """A duplicated name is read through ``X[c]`` (a frame)."""
    X = pd.DataFrame(np.zeros((4, 2)), columns=["a", "a"])
    assert isinstance(fe_column_array(X, "a"), pd.DataFrame)


def test_target_dependent_columns_unchanged_and_series_free(getitem_calls):
    """The target-dependent column sets and the distinct-count test equal the Series rule; a numeric frame is read without ``__getitem__``."""
    from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._binning import _has_more_than_distinct, _target_dependent_columns

    X = _mixed_frame(6000)
    cols = list(X.columns)
    getitem_calls.clear()
    got = _target_dependent_columns(X, cols, include_categorical=True)
    got_num = _target_dependent_columns(X, cols)
    # the reference: the pre-change rule written over Series
    ref_num = {c for c in cols if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique(dropna=True) > 20}
    ref = ref_num | {c for c in cols if pd.api.types.is_bool_dtype(X[c]) or not pd.api.types.is_numeric_dtype(X[c])}
    assert got_num == ref_num
    assert got == ref
    for c in cols:
        if pd.api.types.is_numeric_dtype(X[c]):
            for cap in (0, 1, 2, 3, 50, 999, 5999):
                assert _has_more_than_distinct(fe_column_array(X, c), cap) == (X[c].nunique(dropna=True) > cap), (c, cap)
    getitem_calls.clear()
    _target_dependent_columns(_numeric_frame(), list(_numeric_frame().columns), include_categorical=True)
    assert getitem_calls == []


def test_honest_spec_flags_and_frame_columns_series_free(getitem_calls):
    """The float32-exact flags and the spec's column list are unchanged; a numeric frame is read without ``__getitem__``."""
    from mlframe.feature_selection.filters._honest_spec import _FrameColumns, _float32_exact_flags

    X = _mixed_frame()
    cols = [*X.columns, "absent"]
    nan_by_col = {2: np.zeros(len(X), dtype=bool)}
    flags = _float32_exact_flags(X, cols, nan_by_col)
    assert flags.tolist() == [True, False, False, False, True, True, True, False, True, True, True]
    fc = _FrameColumns(X, cols, len(X), np.float64, {})
    assert fc._cols == [c if c in X.columns and pd.api.types.is_numeric_dtype(X[c]) else None for c in cols]
    Xn = _numeric_frame()
    getitem_calls.clear()
    _float32_exact_flags(Xn, list(Xn.columns), {})
    _FrameColumns(Xn, list(Xn.columns), len(Xn), np.float32, {})
    assert getitem_calls == []


def test_fingerprint_column_reads_match_and_series_free(getitem_calls):
    """Fingerprint column values, categories and cell samples are unchanged; a numeric frame is read without ``__getitem__``."""
    from mlframe.feature_selection.filters._mrmr_fingerprints import _column_categories, _column_cell_sample, _column_values

    X = _mixed_frame()
    rows = np.array([0, 5, 17, 299])
    for c in X.columns:
        s = X[c]
        ref = np.asarray(s.cat.codes.to_numpy()) if isinstance(s.dtype, pd.CategoricalDtype) else np.asarray(s.to_numpy())
        got = _column_values(X, c)
        np.testing.assert_array_equal(got, ref)
        assert got.dtype == ref.dtype
        np.testing.assert_array_equal(_column_values(X, c, rows), ref[rows])
    assert _column_categories(X, "cat") == ("a", "b", "c")
    assert _column_categories(X, "f32") is None
    # out-of-range positions are dropped, in any order
    a = _column_cell_sample(X, "f64", [3, 400, 1])
    assert a == np.ascontiguousarray(X["f64"].to_numpy()[[3, 1]]).tobytes()
    assert _column_cell_sample(X, "f64", [500]) == ()
    Xn = _numeric_frame()
    getitem_calls.clear()
    for c in Xn.columns:
        _column_values(Xn, c)
        _column_values(Xn, c, rows[:2])
        _column_categories(Xn, c)
        _column_cell_sample(Xn, c, np.arange(0, 200, 7))
    assert getitem_calls == []


def test_degenerate_column_reads_series_free(getitem_calls):
    """The degenerate scan reads read-only block views, without ``__getitem__``."""
    from mlframe.feature_selection.filters._mrmr_degenerate import _column_arrays, _column_values

    Xn = _numeric_frame()
    getitem_calls.clear()
    pairs = list(_column_arrays(Xn))
    one = _column_values(Xn, "c3")
    assert getitem_calls == []
    for name, v in pairs:
        np.testing.assert_array_equal(v, Xn[name].to_numpy())
        assert not v.flags.writeable  # the frame's block is never handed out writable
    np.testing.assert_array_equal(one, Xn["c3"].to_numpy())


def test_passthrough_and_float_columns_series_free(getitem_calls):
    """Passthrough detection and the float columns of validate_transform are unchanged; a numeric frame is read without ``__getitem__``."""
    from mlframe.feature_selection.filters._mrmr_passthrough import detect_passthrough_columns
    from mlframe.feature_selection.filters._mrmr_validate_transform import _float_column_arrays

    X = _mixed_frame()
    X["text"] = ["a fairly long free text cell number %d with words" % i for i in range(len(X))]
    X["emb"] = [np.ones(3)] * len(X)
    assert detect_passthrough_columns(X) == (["emb"], ["text"])
    got = _float_column_arrays(X)
    assert [c for c, _ in got] == ["f32", "f64", "f64_nan"]
    for c, v in got:
        np.testing.assert_array_equal(v, X[c].to_numpy())
    Xn = _numeric_frame()
    getitem_calls.clear()
    assert detect_passthrough_columns(Xn) == ([], [])
    assert getitem_calls == []


def test_exact_integer_scan_and_stack_column_reads():
    """The categorise stack reads equal ``to_numpy(dtype, na_value=nan)``; the exact-integer scan still shifts a large integer column and leaves a float32 frame alone."""
    from mlframe.feature_selection.filters.discretization._discretization_dataset import _column_as, _exact_integer_columns

    X = _mixed_frame()
    X["big"] = np.arange(len(X), dtype=np.int64) + 2**30
    for c in ["f32", "f64", "f64_nan", "i64", "i8", "b", "nullable"]:
        np.testing.assert_array_equal(_column_as(X, c, np.float32), X[c].to_numpy(dtype=np.float32, na_value=np.nan))
    num = ["f32", "f64", "f64_nan", "i64", "i8", "big"]
    out, dt = _exact_integer_columns(X, num, np.float32, False)
    assert dt == np.float32
    assert int(out["big"].min()) == 0  # shifted by its minimum
    Xs = X[["f32", "i8"]]
    same, dt2 = _exact_integer_columns(Xs, ["f32", "i8"], np.float32, False)
    assert same is Xs and dt2 == np.float32


def test_restore_caller_frame_columns_drops_only_added():
    """Only the columns a fit added are dropped."""
    from mlframe.utils.misc import _restore_caller_frame_columns

    X = _numeric_frame()
    orig = list(X.columns)
    X["new1"] = 1.0
    X["new2"] = 2.0
    _restore_caller_frame_columns(X, orig)
    assert list(X.columns) == orig


class _OwnColumnReads(pd.DataFrame):
    """A frame class whose column reads go through its own ``__getitem__`` (doubles every value)."""

    @property
    def _constructor(self):
        """Keep the class through pandas operations."""
        return _OwnColumnReads

    def __getitem__(self, key):
        """Double the values of a single column read."""
        got = super().__getitem__(key)
        return got * 2 if isinstance(key, str) else got


def test_a_frame_class_with_its_own_column_reads_is_read_through_it():
    """A frame class that overrides ``__getitem__`` is read through the override."""
    from mlframe.feature_selection.filters._fe_frame_ops import fe_column_values

    X = _OwnColumnReads({"a": np.arange(5.0), "b": np.arange(5.0)})
    np.testing.assert_array_equal(fe_column_values(X, "a"), np.arange(5.0) * 2)
    assert isinstance(fe_column_array(X, "a"), pd.Series)
