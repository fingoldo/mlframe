"""A host-side cache or copy takes a share of the RAM free now, up to its cap."""

from __future__ import annotations

from mlframe.feature_selection.filters import _feature_engineering_mem_budget as B


def test_host_share_is_a_share_of_the_free_ram_up_to_the_cap(monkeypatch):
    """Plenty of RAM gives the cap, little RAM a share of it, an unreadable probe the cap."""
    cap = 1 << 30
    for avail, want in ((64 << 30, cap), (2 << 30, (2 << 30) // 4), (0, 0), (-1, cap)):
        monkeypatch.setattr(B, "_available_ram_bytes_cached", lambda avail=avail: avail)
        assert B.host_share_bytes(cap, 0.25) == want, avail
