"""The scoring memo's column keys come from tiled-transposed blocks: the same keys as a contiguous copy per column, for row- and column-major matrices.

numpy's strided copy of ``X[:, j0:j1].T`` of a row-major 30000 x 2000 float32 matrix cost 0.7 s per hash pass inside the fit (and the KSG memo gathered each column on its own);
the tiled transpose shares each cache line among 16 neighbouring columns."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fast_host_ops
from mlframe.feature_selection.filters._fe_resident_operands import _content_hash
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_scoring_memo as M


@pytest.mark.parametrize("order", ["C", "F"])
def test_column_hashes_equal_the_per_column_hashes(order):
    """Every key is the hash of ``np.ascontiguousarray(X[:, j])``, across block borders."""
    rng = np.random.default_rng(0)
    X = np.asarray(rng.standard_normal((500, 2 * M._HASH_BLOCK_COLS + 7)).astype(np.float32), order=order)
    M._COLUMN_HASHES.clear()
    assert M._column_hashes(X) == [_content_hash(np.ascontiguousarray(X[:, j])) for j in range(X.shape[1])]


def test_row_major_blocks_go_through_the_tiled_transpose(monkeypatch):
    """A row-major matrix is copied by ``rows_of_columns``, a column-major one is not copied at all."""
    calls = []
    real = _fast_host_ops.rows_of_columns
    monkeypatch.setattr(_fast_host_ops, "rows_of_columns", lambda cols: calls.append(len(cols)) or real(cols))
    X = np.random.default_rng(1).standard_normal((300, 100)).astype(np.float32)
    list(M._column_blocks(X))
    assert sum(calls) == 100
    calls.clear()
    list(M._column_blocks(np.asfortranarray(X)))
    assert not calls


def test_ksg_keys_are_shared_by_single_and_double_precision_copies(monkeypatch):
    """Inside a memo scope the double-precision copy of a float32 matrix is a pure hit: the keys still hash the values widened to double."""
    from mlframe.feature_selection.filters import _ksg_cd_fast

    rng = np.random.default_rng(2)
    X = rng.standard_normal((400, 70)).astype(np.float32)
    y = rng.integers(0, 2, 400)
    scored = []
    real = _ksg_cd_fast.ksg_mi_discrete_target_columns

    def spy(Xs, *a, **k):
        """Count the columns that reach the KSG kernel."""
        scored.append(Xs.shape[1])
        return real(Xs, *a, **k)

    monkeypatch.setattr(_ksg_cd_fast, "ksg_mi_discrete_target_columns", spy)
    with M.orth_scoring_memo_scope():
        first = M.cached_ksg_columns(X, y, n_neighbors=3, random_state=0)
        second = M.cached_ksg_columns(X.astype(np.float64), y, n_neighbors=3, random_state=0)
    assert scored == [70]
    np.testing.assert_array_equal(first, second)
