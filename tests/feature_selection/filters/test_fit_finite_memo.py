"""Within a fit, the honest spec's finite pass picks its flags out of the fit-entry inf check's pass over the same frame matrix instead of reading the matrix again; outside a fit, or
after the frame changed between fits, the matrix is scanned afresh."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _fast_host_finite, _fit_finite_memo
from mlframe.feature_selection.filters._fast_host_ops import columns_all_finite
from mlframe.feature_selection.filters._fit_entry_finite_device import finite_frame_columns

#: The kernels that read a frame matrix for ``columns_all_finite``.
_MATRIX_SCANS = ("_finite_columns_rowblocks", "_finite_columns_rowblocks_at", "_finite_columns_colmajor_at")


def _frame(order: str = "C", n: int = 3000, k: int = 40, seed: int = 0) -> "tuple[pd.DataFrame, np.ndarray]":
    """A float32 frame whose columns are views of one ``order``-major array with NaN and +/-inf in three columns, and that array."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, k)).astype(np.float32)
    A[::5, 2] = np.nan
    A[7, 17] = np.inf
    A[11, 33] = -np.inf
    A = np.asarray(A, order=order)
    return pd.DataFrame(A, columns=[f"c{j}" for j in range(k)], copy=False), A


def _arrays(X: pd.DataFrame, names: "list[str]") -> "list[np.ndarray]":
    """The column arrays of ``names``, as the honest spec reads them (views of the frame matrix)."""
    from mlframe.feature_selection.filters._fe_frame_ops import _pandas_column_array

    return [_pandas_column_array(X, c) for c in names]


@pytest.fixture
def in_fit():
    """One fit in flight around the test body."""
    _fit_finite_memo.begin_fit()
    try:
        yield
    finally:
        _fit_finite_memo.end_fit()


def _forbid_rescans(monkeypatch) -> None:
    """Make both subset kernels raise: a call means the matrix was read again."""

    def _boom(*_a, **_k):
        """A rescan of the frame matrix."""
        raise AssertionError("the frame matrix was scanned again")

    for nm in _MATRIX_SCANS:
        monkeypatch.setattr(_fast_host_finite, nm, _boom)


@pytest.mark.parametrize("order", ["C", "F"])
def test_the_honest_pass_reuses_the_fit_entry_flags(monkeypatch, in_fit, order):
    """After ``finite_frame_columns`` the subset pass reads no matrix and gives the per-column numpy answer for a scattered pick of columns."""
    X, A = _frame(order)
    names = list(X.columns)
    clean = finite_frame_columns(X, names, np.float32)
    assert clean == set(names) - {"c2", "c17", "c33"}
    assert _fit_finite_memo.cached_column_flags(A) is not None or _fit_finite_memo.cached_column_flags(X["c0"].to_numpy().base) is not None
    pick = ["c33", "c0", "c2", "c5", "c17", "c9", "c21", "c30", "c1", "c12"]
    arrays = _arrays(X, pick)
    _forbid_rescans(monkeypatch)
    got = columns_all_finite(arrays)
    assert got.tolist() == [bool(np.isfinite(a).all()) for a in arrays]


def test_outside_a_fit_nothing_is_kept():
    """With no fit in flight the flags are neither recorded nor served."""
    X, _A = _frame()
    finite_frame_columns(X, list(X.columns), np.float32)
    base = X["c0"].to_numpy().base
    assert _fit_finite_memo.cached_column_flags(base) is None
    assert not _fit_finite_memo._MEMO


def test_a_frame_changed_between_fits_is_scanned_again():
    """The next fit's entry empties the memo: a NaN written into the frame after the first fit is seen by the second."""
    X, A = _frame()
    names = list(X.columns)
    _fit_finite_memo.begin_fit()
    try:
        assert "c4" in finite_frame_columns(X, names, np.float32)
    finally:
        _fit_finite_memo.end_fit()
    assert not _fit_finite_memo._MEMO  # the last fit out drops the entries
    _fit_finite_memo.begin_fit()
    _fit_finite_memo.begin_fit()  # a second, concurrent fit
    try:
        A[3, 4] = np.nan
        X4 = _arrays(X, names)
        assert not columns_all_finite(X4)[4]
        assert "c4" not in finite_frame_columns(X, names, np.float32)
        _fit_finite_memo.end_fit()
        assert _fit_finite_memo._MEMO  # one fit is still in flight: the entry stays
    finally:
        _fit_finite_memo.end_fit()
    assert not _fit_finite_memo._MEMO


@pytest.mark.parametrize("order", ["C", "F"])
def test_recorded_columns_serve_a_subset_and_an_unrecorded_column_is_scanned(monkeypatch, in_fit, order):
    """``record_array_flags`` (the device inf check's flags) covers the columns it was given: a pick inside them reads no matrix, a pick with one more column reads it."""
    X, _A = _frame(order)
    names = [f"c{j}" for j in range(0, 40, 2)] + ["c17", "c33"]
    arrays = _arrays(X, names)
    _fit_finite_memo.record_array_flags(arrays, [bool(np.isfinite(a).all()) for a in arrays])
    pick = ["c2", "c4", "c17", "c33", "c10", "c12", "c14", "c16", "c18", "c20"]
    with monkeypatch.context() as mp:
        _forbid_rescans(mp)
        got = columns_all_finite(_arrays(X, pick))
    assert got.tolist() == [bool(np.isfinite(a).all()) for a in _arrays(X, pick)]
    calls = []
    for nm in _MATRIX_SCANS:
        orig = getattr(_fast_host_finite, nm)

        def _spy(*a, _o=orig, **k):
            """Count the scan and run it."""
            calls.append(1)
            return _o(*a, **k)

        monkeypatch.setattr(_fast_host_finite, nm, _spy)
    more = [*pick, "c1"]
    got = columns_all_finite(_arrays(X, more))
    assert calls, "an unrecorded column must be read from the matrix"
    assert got.tolist() == [bool(np.isfinite(a).all()) for a in _arrays(X, more)]


@pytest.mark.parametrize("k", [1, 63, 64, 65, 200])
def test_branch_free_row_major_scans_give_the_reference_flags(k):
    """The branch-free row-major scans (whole matrix and picked columns) give the flags of the branching reference kernels, NaN, both infinities and finite columns included."""
    rng = np.random.default_rng(k)
    A = rng.standard_normal((700, k)).astype(np.float32)
    A[rng.integers(0, 700, k // 3 + 1), rng.integers(0, k, k // 3 + 1)] = np.nan
    if k > 2:
        A[5, 1] = np.inf
        A[9, k - 1] = -np.inf
    for X in (A, A.astype(np.float64)):  # Intentional float64: the double input of the scans
        ref, got = np.empty(k, dtype=np.bool_), np.empty(k, dtype=np.bool_)
        _fast_host_finite._finite_columns_rowmajor(X, ref)
        _fast_host_finite._finite_columns_rowmajor_branchfree(X, got)
        np.testing.assert_array_equal(got, ref)
        np.testing.assert_array_equal(got, np.isfinite(X).all(axis=0))
        idx = rng.permutation(k)[: max(1, k // 2)].astype(np.int64)
        ref_at, got_at = np.empty(idx.size, dtype=np.bool_), np.empty(idx.size, dtype=np.bool_)
        _fast_host_finite._finite_columns_rowmajor_at(X, idx, ref_at)
        _fast_host_finite._finite_columns_rowmajor_at_branchfree(X, idx, got_at)
        np.testing.assert_array_equal(got_at, ref_at)
        _fast_host_finite._finite_columns_rowblocks_at(X, idx, _fast_host_finite._rowblock_count(700, idx.size), got_at)
        np.testing.assert_array_equal(got_at, ref_at)
        _fast_host_finite._finite_columns_rowblocks(X, 0, k, _fast_host_finite._rowblock_count(700, k), got)
        np.testing.assert_array_equal(got, ref)
        lo = k // 3
        part = np.empty(k - lo, dtype=np.bool_)
        _fast_host_finite._finite_columns_rowblocks(X, lo, k, _fast_host_finite._rowblock_count(700, k - lo), part)
        np.testing.assert_array_equal(part, ref[lo:])


@pytest.mark.parametrize("n", [1, 5, 3000])
def test_a_contiguous_run_of_frame_columns_takes_the_range_scan(monkeypatch, n):
    """Consecutive columns of a row-major frame matrix are read by the column-range row-block scan (no gather), a scattered pick by the gathered one; both give numpy's flags."""
    rng = np.random.default_rng(n)
    A = rng.standard_normal((n, 300)).astype(np.float32)
    A[n - 1, 7] = np.nan
    A[0, 150] = -np.inf
    A[n // 2, 299] = np.inf
    cols = [A[:, j] for j in range(300)]
    calls = {nm: 0 for nm in _MATRIX_SCANS}
    for nm in _MATRIX_SCANS:
        orig = getattr(_fast_host_finite, nm)

        def _spy(*a, _o=orig, _nm=nm, **k):
            """Count the scan and run it."""
            calls[_nm] += 1
            return _o(*a, **k)

        monkeypatch.setattr(_fast_host_finite, nm, _spy)
    want = np.isfinite(A).all(axis=0)
    np.testing.assert_array_equal(columns_all_finite(cols[100:]), want[100:])
    assert calls == {"_finite_columns_rowblocks": 1, "_finite_columns_rowblocks_at": 0, "_finite_columns_colmajor_at": 0}
    pick = [299, 7, 3, 150, 9, 11, 13, 15, 17]
    np.testing.assert_array_equal(columns_all_finite([cols[j] for j in pick]), want[pick])
    assert calls["_finite_columns_rowblocks_at"] == 1
    np.testing.assert_array_equal(_fast_host_finite.finite_columns(A), want)
