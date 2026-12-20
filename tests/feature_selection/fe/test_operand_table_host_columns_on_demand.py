"""Host operand-table columns that the device table holds are computed on the host only when a host reader asks for them.

With the device table chosen, the plain unary columns of the pair search are built on the device and not copied back: ``defer_host_columns`` leaves them NaN in the
host table and ``operand_column`` / ``fill_operand_table`` compute exactly the ones a host reader touches, with the same unary as the host build.
"""

from __future__ import annotations

import gc
import threading

import numpy as np
import pytest

from mlframe.feature_selection.filters import _gpu_resident_operand_build as B


@pytest.fixture(autouse=True)
def _fresh_registry(monkeypatch):
    """Each test starts from an empty registry of pending host columns."""
    monkeypatch.setattr(B, "_PENDING_HOST_COLUMNS", {})


def _table(n: int = 500, seed: int = 0):
    """A host table whose columns 1 and 3 are deferred (``sqrt(|x|)`` and ``x**2`` of two raw columns) and 0, 2 written by the host build."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n, 2))
    tv = np.empty((n, 4), dtype=np.float32)
    tv[:, 0] = raw[:, 0]
    tv[:, 2] = raw[:, 1]
    deferred = {1: (raw[:, 0], lambda v: np.sqrt(np.abs(v))), 3: (raw[:, 1], np.square)}
    want = {1: np.sqrt(np.abs(raw[:, 0])).astype(np.float32), 3: np.square(raw[:, 1]).astype(np.float32)}
    return tv, deferred, want


def test_a_deferred_column_is_nan_until_read_then_equals_the_host_unary():
    """Unread columns stay NaN (a reader that bypasses the accessor cannot see stale memory); a read computes that column only."""
    tv, deferred, want = _table()
    B.defer_host_columns(tv, deferred)
    assert not deferred, "the pending columns move into the registry"
    assert np.isnan(tv[:, 1]).all() and np.isnan(tv[:, 3]).all()
    np.testing.assert_array_equal(B.operand_column(tv, 1), want[1])
    assert np.isnan(tv[:, 3]).all(), "only the column read is computed"
    np.testing.assert_array_equal(B.operand_column(tv, 0), tv[:, 0])
    B.fill_operand_table(tv)
    np.testing.assert_array_equal(tv[:, 3], want[3])


def test_fill_operand_table_computes_only_the_named_columns():
    """The host chunk kernel fills just the operand columns it reads."""
    tv, deferred, want = _table()
    B.defer_host_columns(tv, deferred)
    B.fill_operand_table(tv, np.array([3, 3, 0]))
    np.testing.assert_array_equal(tv[:, 3], want[3])
    assert np.isnan(tv[:, 1]).all()


def test_the_registry_entry_goes_with_the_table():
    """The registry holds the table weakly: it drops the entry when the table is freed, and an unrelated array of the same shape is never filled."""
    tv, deferred, _want = _table()
    B.defer_host_columns(tv, deferred)
    assert len(B._PENDING_HOST_COLUMNS) == 1
    other = np.full_like(tv, 7.0)
    np.testing.assert_array_equal(B.operand_column(other, 1), np.full(tv.shape[0], 7.0, dtype=np.float32))
    del tv
    gc.collect()
    assert not B._PENDING_HOST_COLUMNS


def test_concurrent_readers_see_the_whole_column():
    """Threads reading the same pending column all get the computed values (the lock makes a reader wait rather than read a half-written column)."""
    tv, deferred, want = _table(n=200_000)
    B.defer_host_columns(tv, deferred)
    out: list = []
    barrier = threading.Barrier(8)

    def _read():
        """Read column 3 once all threads are ready."""
        barrier.wait()
        out.append(np.array(B.operand_column(tv, 3)))

    threads = [threading.Thread(target=_read) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 8
    for got in out:
        np.testing.assert_array_equal(got, want[3])
