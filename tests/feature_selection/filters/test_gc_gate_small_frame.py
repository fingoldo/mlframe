"""The pre-discretisation garbage collection runs only for a frame that is a visible share of the free RAM."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._mrmr_fit_impl._helpers import collect_garbage_if_frame_is_large


def test_small_frame_skips_collection():
    """A 10k x 20 frame is far below 1/512 of the free RAM."""
    assert collect_garbage_if_frame_is_large(pd.DataFrame(np.zeros((10_000, 20)))) is False


def test_frame_large_against_free_ram_collects(monkeypatch):
    """With 1 MB of free RAM reported, the same frame is a large share."""
    import psutil

    class _Mem:
        """Fake psutil memory record."""

        available = 2**20

    monkeypatch.setattr(psutil, "virtual_memory", lambda: _Mem())
    assert collect_garbage_if_frame_is_large(pd.DataFrame(np.zeros((10_000, 20)))) is True


def test_the_frame_size_is_read_from_its_blocks_without_memory_usage(monkeypatch):
    """The size of a pandas frame is the sum of its blocks' bytes, ``memory_usage``'s total, read without ``memory_usage`` (a Series per column, 0.63 s at 10000 columns)."""
    from mlframe.feature_selection.filters._mrmr_fit_impl._helpers import _frame_nbytes

    A = np.zeros((500, 30), dtype=np.float32)
    frames = [pd.DataFrame(A, copy=False), pd.DataFrame(A).assign(c=pd.Categorical(["q"] * 500), s=pd.Series(["a"] * 500, dtype="string"), o=np.array([None] * 500, dtype=object))]
    want = [int(f.memory_usage(index=False, deep=False).sum()) for f in frames]

    def _boom(*_a, **_k):
        """``memory_usage`` must not run."""
        raise AssertionError("memory_usage was called")

    monkeypatch.setattr(pd.DataFrame, "memory_usage", _boom)
    assert [_frame_nbytes(f) for f in frames] == want
