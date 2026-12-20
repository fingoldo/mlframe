"""``SuiteArtefactCache.put`` reports False when eviction (which counts the sha256 sidecar) removes the entry it just wrote."""

from __future__ import annotations

import os

from mlframe.training.suite_artefact_cache import SuiteArtefactCache


def test_put_returns_false_when_entry_evicted_by_sidecar_bytes(tmp_path):
    """A pickle just under the limit passes the oversize check, but pickle plus sidecar exceeds it and is evicted at once."""
    probe = SuiteArtefactCache(str(tmp_path / "probe"), bytes_limit=10**9)
    assert probe.put("k", b"x" * 400)
    pkl = probe._path("k")
    pkl_size = os.path.getsize(pkl)
    sidecar_size = os.path.getsize(pkl + ".sha256")
    assert sidecar_size > 0
    cache = SuiteArtefactCache(str(tmp_path / "real"), bytes_limit=pkl_size + sidecar_size - 1)
    assert cache.put("k", b"x" * 400) is False
    assert not os.path.exists(cache._path("k"))
