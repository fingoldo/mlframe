"""Column hashes of the scoring memo: blocked hashing gives the keys the whole-matrix transposed copy gave, and the scorers of one batch hash a matrix once."""

import numpy as np

from mlframe.feature_selection.filters._fe_resident_operands import _content_hash
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_scoring_memo as M


def test_blocked_keys_equal_whole_transposed_copy_keys():
    """Keys over more than one block (and a ragged last block) equal those hashed from one transposed copy, for C and F layouts."""
    rng = np.random.default_rng(1)
    base = rng.standard_normal((500, 2 * M._HASH_BLOCK_COLS + 7)).astype(np.float32)
    for X in (np.ascontiguousarray(base), np.asfortranarray(base)):
        rows = np.ascontiguousarray(X.T)
        want = [("t", str(rows.dtype), int(rows.shape[1]), _content_hash(rows[j])) for j in range(rows.shape[0])]
        assert M._column_keys(X, ("t",)) == want


def test_the_same_matrix_is_hashed_once(monkeypatch):
    """A second key request for the same live matrix reuses its hashes; a different matrix is hashed afresh."""
    calls = []
    from mlframe.feature_selection.filters import _fe_resident_operands as R

    orig = R._content_hash
    monkeypatch.setattr(R, "_content_hash", lambda a: (calls.append(1), orig(a))[1])
    monkeypatch.setattr(M, "_COLUMN_HASHES", [])
    X = np.arange(40, dtype=np.float32).reshape(10, 4)
    M._column_keys(X, ("a",))
    n = len(calls)
    assert n == 4
    M._column_keys(X, ("b",))
    assert len(calls) == n
    M._column_keys(X.copy(), ("a",))
    assert len(calls) == n + 4
