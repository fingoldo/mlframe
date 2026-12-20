"""Column hashes of the scoring memo: blocked hashing gives the keys the whole-matrix transposed copy gave, and the scorers of one batch hash a matrix once."""

import numpy as np

from mlframe.feature_selection.filters._fe_resident_operands import _content_hash
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_scoring_memo as M


def test_blocked_keys_equal_whole_transposed_copy_keys():
    """Keys over more than one block (and a ragged last block) equal those hashed from one transposed copy, for C and F layouts: the 128-bit column hash for floats, the byte hash for integers."""
    from mlframe.feature_selection.filters._column_content_hash import _row_hashes_njit

    rng = np.random.default_rng(1)
    base = rng.standard_normal((500, 2 * M._HASH_BLOCK_COLS + 7)).astype(np.float32)
    for X in (np.ascontiguousarray(base), np.asfortranarray(base)):
        rows = np.ascontiguousarray(X.T)
        h = np.empty((rows.shape[0], 2), dtype=np.uint64)
        _row_hashes_njit(rows, h)
        want = [("t", str(rows.dtype), int(rows.shape[1]), tuple(r)) for r in h.tolist()]
        assert M._column_keys(X, ("t",)) == want
    ints = rng.integers(0, 1 << 40, (300, M._HASH_BLOCK_COLS + 3))
    for X in (np.ascontiguousarray(ints), np.asfortranarray(ints)):
        rows = np.ascontiguousarray(X.T)
        assert M._column_keys(X, ("t",)) == [("t", str(rows.dtype), int(rows.shape[1]), _content_hash(rows[j])) for j in range(rows.shape[0])]


def test_the_same_matrix_is_hashed_once(monkeypatch):
    """A second key request for the same live matrix reuses its hashes; a different matrix is hashed afresh."""
    calls = []
    from mlframe.feature_selection.filters import _column_content_hash as H

    orig = H.column_hashes_host
    monkeypatch.setattr(H, "column_hashes_host", lambda a: (calls.append(a.shape[1]), orig(a))[1])
    monkeypatch.setattr(M, "_COLUMN_HASHES", [])
    X = np.arange(40, dtype=np.float32).reshape(10, 4)
    M._column_keys(X, ("a",))
    assert calls == [4]
    M._column_keys(X, ("b",))
    assert calls == [4]
    M._column_keys(X.copy(), ("a",))
    assert calls == [4, 4]


def test_finite_columns_matches_numpy_for_layouts_and_dtypes():
    """finite_columns equals np.isfinite(X).all(axis=0) for C, F and strided float arrays and for integers."""
    from mlframe.feature_selection.filters._fast_host_ops import finite_columns

    rng = np.random.default_rng(2)
    base = rng.standard_normal((300, 150))
    base[3, 5], base[299, 149], base[0, 64] = np.nan, np.inf, -np.inf
    for X in (base.astype(np.float32), np.asfortranarray(base), base[:, ::3], base.astype(np.float32)[::2]):
        np.testing.assert_array_equal(finite_columns(X), np.isfinite(X).all(axis=0))
    assert finite_columns(np.arange(12).reshape(3, 4)).all()


def test_tail_dependence_blocks_equal_one_call():
    """The blocked tail-dependence scorer equals one call over the whole transposed matrix."""
    from mlframe.feature_selection.filters import _orthogonal_scorer_auto_fe as A
    from mlframe.feature_selection.filters._orthogonal_tail_dependence_fe import tail_dependence_columns

    rng = np.random.default_rng(4)
    X = rng.standard_normal((800, 2 * A._TAIL_BLOCK_COLS + 9)).astype(np.float32)
    y = (X[:, 0] + rng.standard_normal(800)).astype(np.float32)
    got = A._batch_one_scorer("tail_dep", X, y, nbins=10, random_state=0, n_neighbors=3, copula_n_bins=10, dcor_n_sample=100, call=None)
    np.testing.assert_array_equal(got, tail_dependence_columns(np.ascontiguousarray(X.T), y))


def test_finite_any_all_equals_the_numpy_form():
    """``finite_any_all`` equals ``(isfinite.any(), isfinite.all())`` for float32/float64 columns with and without non-finite entries, and other dtypes."""
    import numpy as np

    from mlframe.feature_selection.filters._fast_host_ops import finite_any_all

    cases = [np.arange(5.0), np.array([np.nan, 1.0]), np.array([1.0, np.inf, 2.0], dtype=np.float32), np.full(4, np.nan), np.array([np.nan, -np.inf]), np.arange(3), np.array([], dtype=float)]
    for x in cases:
        m = np.isfinite(x)
        assert finite_any_all(x) == (bool(m.any()), bool(m.all())), x
