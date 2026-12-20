"""The pair-admission verdicts are scored in chunks of blocks, and a chunk the card cannot hold is halved."""

import numpy as np
import pytest


def test_out_of_memory_chunk_is_split_and_gives_the_same_verdicts(monkeypatch):
    """A device out-of-memory error on a multi-block chunk is retried in two halves; the verdicts keep their block order."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._mrmr_fe_step import _pair_admission_batch as mod

    calls = []

    def fake(_data_dev, _data_host, y, blocks):
        """Raise out of memory for a chunk of more than two blocks, else one verdict per block."""
        calls.append(len(blocks))
        if len(blocks) > 2:
            raise cp.cuda.memory.OutOfMemoryError(1, 0)
        return [(np.array([b[0]]), np.array([0.0]), np.array([0.0])) for b in blocks]

    monkeypatch.setattr(mod, "_verdicts_for_blocks", fake)
    monkeypatch.setattr(mod, "_CHUNK_CELL_BYTES", 1 << 40)
    blocks = [(i, [i], [i]) for i in range(5)]
    got = mod._verdicts_in_chunks(None, None, np.zeros(10, dtype=np.int64), blocks)
    assert [int(g[0][0]) for g in got] == [0, 1, 2, 3, 4]
    assert calls[0] == 5 and max(calls[1:]) <= 3
