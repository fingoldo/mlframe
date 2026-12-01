"""An abandoned ``ColumnArena`` removes its memmap files without an explicit ``close()``."""

import gc
import os

import numpy as np

from mlframe.feature_selection.filters._column_arena import ColumnArena


def test_dropped_arena_removes_its_memmap_files(tmp_path):
    """Memmap-backed chunks of an arena that is garbage collected unclosed leave no file behind."""
    arena = ColumnArena(100, chunk_columns=2, memmap_bytes=1, memmap_dir=str(tmp_path))
    arena.append("a", np.arange(100, dtype=np.float32))
    files = list(arena._files)
    assert files and all(os.path.exists(f) for f in files)
    del arena
    gc.collect()
    assert not any(os.path.exists(f) for f in files)


def test_close_removes_files_and_is_idempotent(tmp_path):
    """``close`` deletes the memmap files and a second call is harmless."""
    arena = ColumnArena(100, chunk_columns=2, memmap_bytes=1, memmap_dir=str(tmp_path))
    arena.append("a", np.arange(100, dtype=np.float32))
    files = list(arena._files)
    assert files
    arena.close()
    arena.close()
    assert not any(os.path.exists(f) for f in files)
