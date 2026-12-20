"""The shared column scan of a frame matrix gives numpy's NaN and finite counts, the per-column ``varies`` verdict, and one digest for a column whatever layout it is read in."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fit_finite_memo
from mlframe.feature_selection.filters import _frame_column_scan as fcs


def _matrix(dtype, n: int, k: int, seed: int = 0) -> np.ndarray:
    """A float matrix with NaN, both infinities, constant, all-NaN and signed-zero columns."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, k)).astype(dtype)
    if n > 2 and k > 5:
        A[rng.integers(0, n, k), rng.integers(0, k, k)] = np.nan
        A[:, 1] = 2.5
        A[0, 1] = np.nan
        A[:, 2] = np.nan
        A[1, 3] = np.inf
        A[2, 3] = -np.inf
        A[:, 4] = -0.0
        A[2, 4] = 0.0
        A[:, 5] = A[:, 0]
    return A


def _numpy_counts(A: np.ndarray) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """NaN count, finite count and ``varies`` of each column by numpy."""
    varies = []
    for j in range(A.shape[1]):
        c = A[:, j]
        nn = c[~np.isnan(c)]
        varies.append(bool(nn.size and (nn != nn[0]).any()))
    return np.isnan(A).sum(0), np.isfinite(A).sum(0), np.array(varies, dtype=bool)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])  # Intentional float64: the double-precision scan kernels
@pytest.mark.parametrize("shape", [(1, 3), (7, 70), (3001, 1100), (0, 4)])
def test_row_major_column_major_and_single_columns_agree(dtype, shape):
    """The row-block scan of a row-major matrix, the column scan of a column-major one and the scan of each column alone give the same outputs, and the counts are numpy's."""
    A = _matrix(dtype, *shape)
    r = fcs.scan_matrix(A)
    f = fcs.scan_matrix(np.asfortranarray(A))
    alone = [fcs.scan_column(A[:, j]) for j in range(A.shape[1])]
    lanes = np.stack([c.lanes[0] for c in alone])
    np.testing.assert_array_equal(r.lanes, lanes)
    np.testing.assert_array_equal(f.lanes, lanes)
    for field in ("n_nan", "n_fin", "varies"):
        want = np.array([getattr(c, field)[0] for c in alone])
        np.testing.assert_array_equal(getattr(r, field), want)
        np.testing.assert_array_equal(getattr(f, field), want)
    if A.shape[0]:
        for got, want in zip((r.n_nan, r.n_fin, r.varies), _numpy_counts(A)):
            np.testing.assert_array_equal(got, want)
    if A.shape[1] > 1:
        np.testing.assert_array_equal(fcs.scan_matrix(A, 1, A.shape[1]).lanes, lanes[1:])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])  # Intentional float64: the double-precision scan kernels
def test_a_changed_word_changes_every_lane_and_equal_columns_share_a_digest(dtype):
    """One value moved by one unit in the last place changes all four lanes of its column only; a column copy has its source's digest."""
    A = _matrix(dtype, 2000, 40)
    before = fcs.scan_matrix(A).lanes
    assert fcs.lanes_key(before[5]) == fcs.lanes_key(before[0])
    B = A.copy()
    B[1000, 17] = np.nextafter(B[1000, 17], dtype(np.inf))
    after = fcs.scan_matrix(B).lanes
    assert (after[17] != before[17]).all()
    np.testing.assert_array_equal(np.delete(after, 17, axis=0), np.delete(before, 17, axis=0))
    assert len({fcs.lanes_digest(row) for row in before}) == 39  # every column distinct but the copy


def test_other_dtypes_and_layouts_are_declined():
    """Integer matrices, 3-D arrays and non-contiguous 2-D views give ``None``."""
    assert fcs.scan_matrix(np.zeros((5, 3), dtype=np.int32)) is None
    assert fcs.scan_matrix(np.zeros((5, 3, 2), dtype=np.float32)) is None
    assert fcs.scan_matrix(np.zeros((6, 8), dtype=np.float32)[::2, ::2]) is None
    assert fcs.scan_column(np.zeros(5, dtype=np.int64)) is None


def test_a_column_resolves_to_its_matrix_in_each_layout():
    """A column of a row-major matrix, of a column-major one and a row of a ``(k, n)`` block (pandas' own layout) resolve to the ``(n, k)`` matrix and their position in it."""
    A = _matrix(np.float32, 300, 12)
    for M in (A, np.asfortranarray(A), np.ascontiguousarray(A.T).T):
        for j in (0, 7, 11):
            got = fcs.column_matrix(M[:, j])
            assert got is not None and got[1] == j and got[0].shape == A.shape
            np.testing.assert_array_equal(got[0][:, j], A[:, j])
    assert fcs.column_matrix(np.ascontiguousarray(A[:, 3])) is None


def test_the_fit_memo_serves_one_scan_to_every_view_of_a_matrix(monkeypatch):
    """Inside a fit the scan of a matrix is recorded once and served for another view object of the same memory (pandas hands out a new transposed view per read); outside a fit it
    is computed every time."""
    A = _matrix(np.float32, 500, 30)
    calls = []
    real = fcs.scan_matrix

    def _spy(*a, **k):
        """Count the scans."""
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(fcs, "scan_matrix", _spy)
    fcs.matrix_scan(A)
    fcs.matrix_scan(A)
    assert len(calls) == 2
    _fit_finite_memo.begin_fit()
    try:
        first = fcs.matrix_scan(A)
        again = fcs.matrix_scan(A.T.T)
        assert again is first and len(calls) == 3
        flags = _fit_finite_memo.frame_column_flags(A)
        np.testing.assert_array_equal(flags, np.isfinite(A).all(axis=0))
        assert len(calls) == 3, "the finite flags come from the recorded scan"
    finally:
        _fit_finite_memo.end_fit()
    fcs.matrix_scan(A)
    assert len(calls) == 4


def test_a_fit_scans_its_frame_matrix_once(monkeypatch):
    """In a fit on a frame built from a row-major float32 matrix, the degenerate audit, the fit-entry inf check and the full content hash share one scan of the matrix, and the fit's
    selection is that of a fit whose hash reads every column alone."""
    import pandas as pd

    from mlframe.feature_selection.filters import MRMR
    from mlframe.feature_selection.filters import _mrmr_fingerprints as fp

    rng = np.random.default_rng(3)
    A = rng.standard_normal((4000, 24)).astype(np.float32)
    X = pd.DataFrame(A, columns=[f"f{j}" for j in range(24)], copy=False)
    y = (A[:, 0] + 0.5 * A[:, 3] > 0).astype(np.int64)
    shapes = []
    real = fcs.scan_matrix

    def _spy(M, *a, **k):
        """Record the shape of every matrix scan."""
        shapes.append(M.shape)
        return real(M, *a, **k)

    monkeypatch.setattr(fcs, "scan_matrix", _spy)
    MRMR._FIT_CACHE.clear()
    a = MRMR(verbose=0, random_seed=0, n_jobs=1, fe_max_steps=0).fit(X, y)
    assert shapes.count(A.shape) == 1, shapes
    monkeypatch.setattr(fcs, "matrix_scan_digests", lambda views, matrix=None: ([None] * len(views), list(range(len(views)))))
    MRMR._FIT_CACHE.clear()
    b = MRMR(verbose=0, random_seed=0, n_jobs=1, fe_max_steps=0).fit(X, y)
    assert list(a.get_feature_names_out()) == list(b.get_feature_names_out())
    assert fp._full_x_content_hash(X, fresh=True)


@pytest.mark.parametrize("layout", ["row_major", "dict"])
def test_a_single_block_frame_is_hashed_without_resolving_each_column(layout, monkeypatch):
    """The full content hash of a frame of one block hands the block to the digests: no column is resolved to its matrix (6 us a column), and the digest equals the one of the
    per-column resolution."""
    import pandas as pd

    from mlframe.feature_selection.filters._mrmr_fingerprints import _full_named_frame_hash

    rng = np.random.default_rng(4)
    A = rng.standard_normal((3000, 40)).astype(np.float32)
    names = [f"c{j}" for j in range(40)]
    X = pd.DataFrame(A, columns=names, copy=False) if layout == "row_major" else pd.DataFrame({c: A[:, j].copy() for j, c in enumerate(names)})
    want = _full_named_frame_hash(X, X.shape, fresh=True)
    calls: list = []
    real = fcs.column_matrix
    monkeypatch.setattr(fcs, "column_matrix", lambda c, _r=real: (calls.append(1), _r(c))[1])
    assert _full_named_frame_hash(X, X.shape, fresh=True) == want
    assert calls == []
    monkeypatch.undo()
    from mlframe.feature_selection.filters import _mrmr_fingerprints as F

    monkeypatch.setattr(F, "_single_block_matrix", lambda frame: None)  # the per-column views: each column resolved to its matrix
    assert _full_named_frame_hash(X, X.shape, fresh=True) == want
