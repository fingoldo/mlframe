"""``_merge_adjacent_views`` joins side-by-side column views of one device buffer and leaves everything else alone."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._family_maxt_gate_device import _merge_adjacent_views


def _device_ok() -> bool:
    """Whether a CUDA device answers."""
    try:
        cp.zeros(1)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _device_ok(), reason="needs a CUDA device")


def test_adjacent_columns_merge_and_keep_values():
    """Four neighbouring one-column views become one 4-column view with the same values."""
    base = cp.asarray(np.arange(40, dtype=np.int8).reshape(10, 4))
    merged = _merge_adjacent_views(cp, [base[:, j : j + 1] for j in range(4)])
    assert len(merged) == 1 and merged[0].shape == (10, 4)
    np.testing.assert_array_equal(cp.asnumpy(merged[0]), cp.asnumpy(base))


def test_gap_or_other_buffer_breaks_the_run():
    """A skipped column and a view of another buffer start new parts; the order of the columns is kept."""
    a = cp.asarray(np.arange(40, dtype=np.int8).reshape(10, 4))
    b = cp.asarray(np.arange(40, 80, dtype=np.int8).reshape(10, 4))
    merged = _merge_adjacent_views(cp, [a[:, 0:1], a[:, 1:2], a[:, 3:4], b[:, 0:1]])
    assert [m.shape[1] for m in merged] == [2, 1, 1]
    flat = np.concatenate([cp.asnumpy(m) for m in merged], axis=1)
    np.testing.assert_array_equal(flat, np.concatenate([cp.asnumpy(x) for x in (a[:, 0:1], a[:, 1:2], a[:, 3:4], b[:, 0:1])], axis=1))


def test_lazy_columns_of_one_chunk_become_one_slice_per_run():
    """Consecutive lazy columns of a chunk are one device slice; a gap or another chunk starts a new part, and the column order is kept."""
    from types import SimpleNamespace

    from mlframe.feature_selection.filters._family_maxt_gate_device import _merged_device_codes
    from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_chunk_codes import LazyCodeColumn

    a = cp.asarray(np.arange(60, dtype=np.int8).reshape(10, 6))
    b = cp.asarray(np.arange(60, 120, dtype=np.int8).reshape(10, 6))
    ca = SimpleNamespace(_dev=a, shape=(10, 6), dtype=a.dtype)
    cb = SimpleNamespace(_dev=b, shape=(10, 6), dtype=b.dtype)
    cols = [LazyCodeColumn(ca, 0), LazyCodeColumn(ca, 1), LazyCodeColumn(ca, 2), LazyCodeColumn(ca, 4), LazyCodeColumn(cb, 5)]
    parts, widths = _merged_device_codes(cols)
    assert [p.shape[1] for p in parts] == [3, 1, 1] and widths == [1] * 5
    flat = np.concatenate([cp.asnumpy(p) for p in parts], axis=1)
    expect = np.concatenate([cp.asnumpy(a)[:, [0, 1, 2, 4]], cp.asnumpy(b)[:, [5]]], axis=1)
    np.testing.assert_array_equal(flat, expect)
    assert _merged_device_codes([np.zeros((10, 1))]) is None
