"""``item_blocks`` cuts a device operand into consecutive row or column blocks bounded by a byte cap and by a fifth of the room under the pool."""

from __future__ import annotations

import pytest

from mlframe.feature_selection.filters import _device_blocks, _device_budget, _device_sort_safe


@pytest.fixture
def roomy(monkeypatch):
    """A pool with a lot of room, so the cap alone decides the block width."""
    monkeypatch.setattr(_device_sort_safe, "device_room", lambda cp: 10**12)


def test_blocks_cover_every_item_once_in_order(roomy):
    """Check that blocks cover every item once in order."""
    blocks = _device_blocks.item_blocks(None, 1000, 8, cap_bytes=8 * 300)
    assert blocks == [(0, 300), (300, 600), (600, 900), (900, 1000)]


def test_a_cap_below_one_item_still_gives_one_item_per_block(roomy):
    """Check that a cap below one item still gives one item per block."""
    blocks = _device_blocks.item_blocks(None, 5, 1000, cap_bytes=10)
    assert blocks == [(i, i + 1) for i in range(5)]


def test_room_bounds_the_block_when_the_cap_is_larger(monkeypatch):
    """Check that room bounds the block when the cap is larger."""
    need = 8 * 100 * 5  # the bytes a block of 100 items may use: a fifth of the room, once the margin of the budget is taken off
    monkeypatch.setattr(_device_sort_safe, "device_room", lambda cp: _device_budget.MARGIN_FIXED_BYTES + int(need * (1.0 + _device_budget.MARGIN_FRACTION)) + 1)
    blocks = _device_blocks.item_blocks(None, 250, 8, cap_bytes=10**9)
    assert blocks == [(0, 100), (100, 200), (200, 250)]


def test_no_items_no_blocks(roomy):
    """Check that no items no blocks."""
    assert _device_blocks.item_blocks(None, 0, 8) == []
