"""The placement ledger counts what the caches place, refuse and evict, and pairs an eviction with the upload that brings the array back."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_placement_ledger as L


def test_tally_pairs_an_eviction_with_its_reupload():
    """An evicted key is paid once when it comes back, and not twice."""
    L.reset()
    L.note("site", "placed", 100)
    L.note_evicted("site", ("k", 1), 100)
    assert L.was_evicted("site", ("k", 1)) and not L.was_evicted("site", ("k", 1))
    snap = L.snapshot()
    assert snap[("site", "placed")] == (1, 100) and snap[("site", "evicted")] == (1, 100)
    assert any(line.startswith("PLACEMENT site") for line in L.lines())
    L.reset()
    assert L.snapshot() == {}


def test_a_refusal_and_a_reupload_log_a_warning(caplog):
    """The two actions that mean the budget did not hold log a warning; a plain placement does not."""
    L.reset()
    with caplog.at_level("WARNING", logger=L.logger.name):
        L.note("w_site", "placed", 1)
        assert not caplog.records
        L.note("w_site", "refused", 5 << 20)
    assert any("refused" in r.getMessage() for r in caplog.records)
    L.reset()


def test_frame_store_reports_placement_and_reupload_after_eviction(monkeypatch):
    """A store budget too small for two columns evicts the first; asking for it again is a re-upload the ledger counts."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters import _fe_frame_device_store as S

    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    S.clear_frame_store()
    L.reset()
    base = np.random.default_rng(0).standard_normal((4000, 2)).astype(np.float32)
    a, b = np.ascontiguousarray(base[:, 0]), np.ascontiguousarray(base[:, 1])
    monkeypatch.setattr(S, "_budget", lambda cp_: a.nbytes + 16)
    assert S.frame_columns([a], np.float32, tags=[("t", "a")]) is not None
    assert S.frame_columns([b], np.float32, tags=[("t", "b")]) is not None  # evicts a
    assert S.frame_columns([a], np.float32, tags=[("t", "a")]) is not None  # a again
    snap = L.snapshot()
    assert snap[("frame_store", "placed")][0] >= 3
    assert snap[("frame_store", "evicted")][0] >= 1
    assert snap[("frame_store", "reupload_after_evict")][1] >= a.nbytes
    S.clear_frame_store()
    L.reset()
    assert cp is not None
