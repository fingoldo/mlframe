"""``rows_of_columns_at`` gathers picked rows of frame columns in one tiled pass (the candidate-pool pre-screen read 30000 rows of each of 10000 strided columns of a
100000 x 10000 frame a cache line per element); it equals the column-by-column stack for frame views, other columns and a cast, and the pre-screen keeps its results."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._fast_host_ops import rows_of_columns_at
from mlframe.feature_selection.filters._fe_frame_ops import fe_column_values


def _frame(n: int = 5000, k: int = 40, seed: int = 0) -> pd.DataFrame:
    """A float32 frame built from one row-major 2-D array (its columns are strided views of it)."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.standard_normal((n, k)).astype(np.float32), columns=[f"c{j}" for j in range(k)])


def test_frame_views_other_columns_and_a_cast_equal_the_stack():
    """Strided frame views, a separate float64 column and an unsorted, repeating row pick give the stack's values in ``float32``."""
    X = _frame()
    rows = np.random.default_rng(1).integers(0, len(X), 1700)
    cols = [fe_column_values(X, c) for c in ["c3", "c0", "c39", "c17"]]
    cols.insert(2, np.arange(len(X), dtype=np.float64) * 0.5)
    ref = np.stack([np.asarray(c, dtype=np.float32)[rows] for c in cols])
    got = rows_of_columns_at(cols, rows, np.float32)
    assert got.dtype == np.float32 and got.flags.c_contiguous
    assert np.array_equal(got, ref)
    with pytest.raises(IndexError):
        rows_of_columns_at(cols[:1], np.array([len(X)]), np.float32)


def test_the_prescreen_results_are_unchanged():
    """The candidate-pool pre-screen gives the same MI and p-values as when it stacked the columns one by one."""
    from mlframe.feature_selection.filters._mrmr_fit_impl import _candidate_pool as C

    X = _frame(n=3000, k=60, seed=2)
    X["c5"] = X["c5"].where(X.index % 97 != 0, np.nan)  # a non-finite column is left unjudged
    y = (X["c1"].to_numpy() > 0).astype(np.int64) + (X["c7"].to_numpy() > 1).astype(np.int64)
    idx = np.sort(np.random.default_rng(3).choice(len(X), 2000, replace=False))
    names = list(X.columns)
    C._PRESCREEN_MEMO.clear()
    unjudged, mi, p = C._prescreen(X, y, idx, names, 10)
    assert unjudged == {"c5"}
    from mlframe.feature_selection.filters._numba_utils import quantile_codes_block
    from mlframe.feature_selection.filters._mrmr_fit_impl._candidate_pool import marginal_mi_pvalues

    v = np.stack([np.asarray(X[c].to_numpy(), dtype=np.float32)[idx] for c in names if c != "c5"])
    codes = np.empty(v.shape, dtype=np.int16)
    nx = np.empty(v.shape[0], dtype=np.int64)
    quantile_codes_block(v, 10, codes, nx)
    ref_mi, ref_p = marginal_mi_pvalues(codes, nx, y[idx])
    judged = [c for c in names if c != "c5"]
    assert [mi[c] for c in judged] == pytest.approx(ref_mi.tolist(), abs=1e-12)
    assert [p[c] for c in judged] == pytest.approx(ref_p.tolist(), abs=1e-12)
    C._PRESCREEN_MEMO.clear()


def test_numeric_names_read_the_dtypes_once_and_keep_the_one_row_rule():
    """Numpy-dtype columns are judged by their dtype, extension dtypes by the one-row read, absent names skipped, the given order kept."""
    from mlframe.feature_selection.filters._mrmr_fit_impl._candidate_pool import _numeric_names

    X = pd.DataFrame(
        {
            "f": np.arange(4, dtype=np.float32),
            "b": [True, False, True, False],
            "s": list("abcd"),
            "i": pd.array([1, 2, 3, 4], dtype="Int64"),
            "na": pd.array([None, 2, 3, 4], dtype="Int64"),
            "cat": pd.Categorical([1, 2, 1, 2]),
            "u": np.arange(4, dtype=np.uint8),
        }
    )

    def ref(columns):
        """The former one-row rule."""
        return [c for c in (columns if columns is not None else X.columns) if c in X.columns and np.issubdtype(np.asarray(X[c].iloc[:1]).dtype, np.number)]

    assert _numeric_names(X, None) == ref(None)
    order = ["u", "missing", "cat", "na", "f", "s", "i", "b"]
    assert _numeric_names(X, order) == ref(order)
    assert "f" in _numeric_names(X, None) and "s" not in _numeric_names(X, None)
