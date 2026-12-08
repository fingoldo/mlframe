"""The family timer must not leak an in-flight count when its RSS setup raises."""

from __future__ import annotations

import pytest

from mlframe.feature_selection.filters import _fe_family_timing as ft


def test_failing_rss_probe_does_not_leak_inflight(monkeypatch):
    """A raising RSS probe leaves ``_INFLIGHT`` where it was, so a sequential fit never reports false concurrency."""
    monkeypatch.setenv("MLFRAME_FE_FAMILY_RSS", "1")

    def _boom() -> int:
        """Stand-in RSS entry that fails."""
        raise RuntimeError("rss probe failed")

    monkeypatch.setattr(ft, "_rss_enter", _boom)
    before = ft._INFLIGHT
    for _ in range(3):
        with pytest.raises(RuntimeError, match="rss probe failed"):
            with ft.fe_family_timer("setup_failure_family"):
                pass  # never reached: the setup raises first
    assert ft._INFLIGHT == before


def test_normal_call_restores_inflight(monkeypatch):
    """A healthy timed block returns the in-flight count to its starting value."""
    monkeypatch.delenv("MLFRAME_FE_FAMILY_RSS", raising=False)
    before = ft._INFLIGHT
    with ft.fe_family_timer("healthy_family"):
        assert ft._INFLIGHT == before + 1
    assert ft._INFLIGHT == before
