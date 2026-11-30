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
