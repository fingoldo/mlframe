"""The staging block of an upload follows the room the pool has, up to its cap."""

from __future__ import annotations

from mlframe.feature_selection.filters import _fe_gpu_vram as V
from mlframe.feature_selection.filters._device_budget import fit_bytes


def test_staging_block_is_a_share_of_the_room_up_to_the_cap(monkeypatch):
    """A big room gives the cap, a small one a quarter of what fits it with its margin, an unreadable one the cap."""
    cap = 64 << 20
    for room, want in ((100 << 30, cap), (160 << 20, fit_bytes(160 << 20) // 4), (0, cap), (8, 1)):
        monkeypatch.setattr(V, "pool_room_bytes", lambda cp, room=room: room)
        assert V.staging_block_bytes(None, cap) == want, room
