"""The KSG memo scores its missing columns from the resident block in pool-sized blocks: the values of one call, halving on out of memory, a host fallback for a single column."""

from __future__ import annotations

import logging

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _device_blocks, _ksg_cd_fast
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_scoring_memo as M

N, K = 3000, 9


def _data():
    """A float32 frame of ``K`` columns, its resident ``(K, N)`` block and a three-class target."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((N, K)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 3] > 0).astype(np.int64) + (X[:, 5] > 1).astype(np.int64)
    return X, cp.asarray(np.ascontiguousarray(X.T)), y


def _reference(X, y):
    """Every column in one call, outside the memo."""
    return np.asarray(_ksg_cd_fast.ksg_mi_discrete_target_columns(X, y, n_neighbors=3, random_state=0))


def test_partially_cached_columns_scored_in_small_blocks_equal_one_call(monkeypatch):
    """Columns 1, 4 and 7 come from the memo; the six others (not consecutive) are gathered and scored two at a time: the same values as one call."""
    X, block, y = _data()
    want = _reference(X, y)
    seen = []
    real = _ksg_cd_fast.ksg_mi_discrete_target_columns

    def spy(Xs, yy, **kw):
        """Record the width of each scored block."""
        seen.append(Xs.shape[1])
        return real(Xs, yy, **kw)

    with M.orth_scoring_memo_scope():
        M.cached_ksg_columns(X[:, [1, 4, 7]], y, n_neighbors=3, random_state=0, device_block=block[[1, 4, 7]])
        monkeypatch.setattr(_ksg_cd_fast, "ksg_mi_discrete_target_columns", spy)
        monkeypatch.setattr(_device_blocks, "first_block", lambda *a, **k: 2)
        got = M.cached_ksg_columns(X, y, n_neighbors=3, random_state=0, device_block=block)
    assert seen == [2, 2, 2], seen
    np.testing.assert_array_equal(got, want)


def test_an_out_of_memory_block_is_halved_and_a_single_column_falls_back_to_the_host(monkeypatch, caplog):
    """A block wider than one column runs out of memory and is halved; a single column whose resident rows do not fit is scored from its host values with a warning."""
    X, block, y = _data()
    want = _reference(X, y)
    real = _ksg_cd_fast.ksg_mi_discrete_target_columns
    widths = []

    def tight(Xs, yy, device_block=None, **kw):
        """Out of memory for a resident block of more than one column, and for the resident rows of column 0's block."""
        widths.append((Xs.shape[1], device_block is not None))
        if device_block is not None and (Xs.shape[1] > 1 or np.array_equal(Xs[:, 0], X[:, 0])):
            raise cp.cuda.memory.OutOfMemoryError(1 << 28, 0)
        return real(Xs, yy, device_block=device_block, **kw)

    monkeypatch.setattr(_ksg_cd_fast, "ksg_mi_discrete_target_columns", tight)
    monkeypatch.setattr(_device_blocks, "first_block", lambda *a, **k: 4)
    with M.orth_scoring_memo_scope(), caplog.at_level(logging.WARNING):
        got = M.cached_ksg_columns(X, y, n_neighbors=3, random_state=0, device_block=block)
    np.testing.assert_array_equal(got, want)
    assert (4, True) in widths and (2, True) in widths and (1, False) in widths, widths
    assert sum("scored from its host values" in r.getMessage() for r in caplog.records) == 1
