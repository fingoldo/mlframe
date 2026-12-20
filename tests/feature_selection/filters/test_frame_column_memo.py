"""The column memo of the fit's working frame serves the frame's current columns through every change, and the numeric-name filter reads the dtype table once."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _fe_frame_ops as ops


def _direct(X, c):
    """The backing array of column ``c`` read without any memo (``None`` for an absent or repeated label)."""
    try:
        i = X.columns.get_loc(c)
    except KeyError:
        return None
    return X._get_column_array(i) if type(i) is int else None


def _same(X, names):
    """Whether the memo-served array of each of ``names`` holds the frame's current values and dtype."""
    for c in names:
        a, b = ops._pandas_column_array(X, c), _direct(X, c)
        if (a is None) != (b is None):
            return False
        if a is not None and not (a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)):
            return False
    return True


def test_memo_follows_every_change_of_the_frame():
    """Inserts, replacements, copy-on-write sets, deletes, renames, in-place fills and casts all reach the memo-served columns."""
    X = ops.enable_column_memo(pd.DataFrame(np.arange(12, dtype=np.float32).reshape(4, 3), columns=["a", "b", "c"]))
    assert _same(X, "abc")
    assert ops._column_memo(X)  # the reads were memoised
    X["d"] = np.ones(4)
    assert _same(X, "abcd")
    X["a"] = np.full(4, 7.0, np.float32)
    assert _same(X, "abcd")
    X.loc[:, "b"] = np.full(4, 9.0, np.float32)
    assert _same(X, "abcd")
    view = X[["a", "b"]]
    X.iloc[0, 2] = -5.0
    assert _same(X, "abcd")
    del X["d"]
    assert _same(X, "abc")
    X.rename(columns={"a": "z"}, inplace=True)
    assert _same(X, ["z", "b", "c", "a"])
    X.iloc[1, 1] = np.nan
    X.fillna(0, inplace=True)
    assert _same(X, ["z", "b", "c"])
    X["c"] = X["c"].astype("float64")
    assert _same(X, ["z", "b", "c"])
    assert view["a"].iloc[0] == 7.0  # the earlier selection kept its own values


def test_frames_the_fit_does_not_own_get_no_memo():
    """A caller's frame read through the accessors carries no memo (nothing pins its blocks), and the fit's working copy carries one while the caller's frame stays untouched."""
    from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages._inputs import _with_object_column_index

    X = pd.DataFrame(np.zeros((5, 3), np.float32), columns=pd.Index(["a", "b", "c"], dtype="str"))
    ops.fe_column_values(X, "a")
    assert "_mlframe_column_arrays" not in X.__dict__
    W = _with_object_column_index(X)
    assert W is not X and ops._column_memo(W) is not None
    assert W.columns.dtype == np.dtype(object) and X.columns.dtype != np.dtype(object)
    assert _with_object_column_index(W) is W  # the working frame is not copied again
    np.testing.assert_array_equal(ops.fe_column_values(W, "b"), X["b"].to_numpy())


def test_repeated_and_absent_labels():
    """A repeated label and an absent one read as ``None`` through the memo, as without it."""
    X = ops.enable_column_memo(pd.DataFrame([[1.0, 2.0, 3.0]], columns=["x", "x", "y"]))
    assert ops._pandas_column_array(X, "x") is None
    assert ops._pandas_column_array(X, "x") is None
    assert ops._pandas_column_array(X, "nope") is None
    np.testing.assert_array_equal(ops._pandas_column_array(X, "y"), [3.0])


def _mixed_frame() -> pd.DataFrame:
    """A frame with one column of every dtype family the numeric filter tells apart."""
    return pd.DataFrame({
        "f": np.zeros(3, np.float32), "i": np.arange(3), "b": [True, False, True], "s": ["a", "b", "c"],
        "cat": pd.Categorical(["u", "v", "u"]), "n": pd.array([1, None, 3], dtype="Int64"), "t": pd.to_datetime(["2020-01-01"] * 3),
    })


def test_numeric_names_match_the_per_name_filter():
    """``fe_numeric_names`` keeps the names the per-name dtype filter keeps, in the given order (absent names dropped)."""
    X = _mixed_frame()
    names = ["t", "n", "missing", "cat", "s", "b", "i", "f"]
    ref = [nm for nm in names if nm in X.columns and pd.api.types.is_numeric_dtype(ops.fe_column_dtype(X, nm))]
    assert ops.fe_numeric_names(X, names) == ref == ["n", "b", "i", "f"]


def test_numeric_names_of_a_frame_with_repeated_labels():
    """A frame with repeated labels takes the per-name form and still keeps the numeric names, absent ones dropped."""
    X = _mixed_frame()
    X = pd.concat([X, X[["s"]]], axis=1)
    assert ops.fe_numeric_names(X, ["f", "i", "missing"]) == ["f", "i"]
