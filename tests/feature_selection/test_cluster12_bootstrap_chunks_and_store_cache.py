"""12-F10 / 12-F11: the chunked bootstrap gives the same interval as one big draw, and the cell store parses the file once per file state."""

import numpy as np

from mlframe.feature_selection._benchmarks.fs_hybrid import _paired_stats as ps
from mlframe.feature_selection._benchmarks.fs_hybrid._cell_store import JsonlCellStore


def test_chunked_bootstrap_equals_single_draw(monkeypatch):
    """A tiny chunk size reproduces the interval of an unchunked draw."""
    arr = np.random.default_rng(0).normal(size=500)
    whole = ps.row_level_descriptive_ci(arr, n_boot=300, seed=4)
    monkeypatch.setattr(ps, "_BOOT_CHUNK_ELEMENTS", 5000)  # 10 draws per chunk
    chunked = ps.row_level_descriptive_ci(arr, n_boot=300, seed=4)
    assert (whole.low, whole.high) == (chunked.low, chunked.high)


def test_store_parses_once_until_the_file_changes(tmp_path, monkeypatch):
    """schema_versions, load and completed_keys share one parse; an append invalidates it."""
    import json as _json

    store = JsonlCellStore(tmp_path / "cells.jsonl")
    store.append({"cell_key": "a", "status": "ok"})
    calls = []
    real = _json.loads
    from mlframe.feature_selection._benchmarks.fs_hybrid import _cell_store as cs

    monkeypatch.setattr(cs.json, "loads", lambda s, *a, **k: calls.append(1) or real(s, *a, **k))
    store.schema_versions()
    store.load()
    store.completed_keys()
    assert len(calls) == 1
    store.append({"cell_key": "b", "status": "ok"})
    assert store.completed_keys() == {"a", "b"}
    first = next(iter(store.iter_records()))
    first["cell_key"] = "mutated"
    assert store.completed_keys() == {"a", "b"}
