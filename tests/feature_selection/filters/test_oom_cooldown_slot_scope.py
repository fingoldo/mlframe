"""An out-of-memory that hits a stage slot pool's own limit arms the cooldown of that pool's threads only; a device-wide one arms it for every thread.

The 100000x1000 fit ran in a slow mode about one run in three: rank binning in one stage slot ran out of its share, the shared cooldown then declined every other stage's
cushion check for 2 s at a time, and their device work went to the host while the card had room.
"""

from __future__ import annotations

import threading

import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_gpu_vram as vram
from mlframe.feature_selection.filters._fe_device_scheduler import DeviceSlot, stage_device_slot


@pytest.fixture(autouse=True)
def _clean_cooldown():
    """Each test starts and ends with no cooldown armed."""
    vram._reset_gpu_oom_cooldown()
    yield
    vram._reset_gpu_oom_cooldown()


def _slot(budget: int = 64 << 20) -> DeviceSlot:
    """A slot on device 0 with ``budget`` bytes."""
    return DeviceSlot(device_id=0, budget_bytes=budget)


def _overflow_the_slot_pool() -> None:
    """Allocate past the calling thread's slot pool limit and note the out-of-memory from its ``except`` block."""
    try:
        cp.empty(1 << 30, dtype=cp.uint8)
    except cp.cuda.memory.OutOfMemoryError as exc:
        assert "limit set to" in str(exc), "the allocation must fail on the slot pool's limit for this test to mean anything"
        vram.note_gpu_oom()
    else:
        pytest.fail("a 1 GiB allocation fit a 64 MiB slot pool")


def test_a_slot_pool_limit_arms_the_cooldown_of_that_slot_only():
    """After a slot pool runs out of its limit, threads on that pool are in cooldown, a thread on the default pool and one on another slot are not."""
    seen: dict = {}

    def in_slot(key: int, overflow: bool) -> None:
        """Run inside stage slot ``key``; optionally overflow its pool; record the cooldown it sees."""
        with stage_device_slot(_slot(), key=key):
            if overflow:
                _overflow_the_slot_pool()
            seen[key] = vram._in_oom_cooldown()

    t = threading.Thread(target=in_slot, args=(9101, True))
    t.start()
    t.join()
    other = threading.Thread(target=in_slot, args=(9102, False))
    other.start()
    other.join()
    assert seen == {9101: True, 9102: False}
    assert vram._in_oom_cooldown() is False


def test_the_same_slot_sees_its_cooldown_on_a_later_entry():
    """The scope is the persistent slot pool: re-entering the same stage key later, within the window, still declines."""
    def overflow() -> None:
        """Overflow slot 9103's pool."""
        with stage_device_slot(_slot(), key=9103):
            _overflow_the_slot_pool()

    t = threading.Thread(target=overflow)
    t.start()
    t.join()
    with stage_device_slot(_slot(), key=9103):
        assert vram._in_oom_cooldown() is True
        assert vram.fe_gpu_has_vram_cushion(1 << 20) is False


def test_a_device_wide_out_of_memory_arms_the_cooldown_everywhere():
    """An out-of-memory that is not a slot pool's limit (no limit in the message, raised outside any slot) declines every thread, as before."""
    try:
        raise cp.cuda.memory.OutOfMemoryError(1 << 30, 0, 0)
    except cp.cuda.memory.OutOfMemoryError:
        vram.note_gpu_oom()
    assert vram._in_oom_cooldown() is True
    with stage_device_slot(_slot(), key=9104):
        assert vram._in_oom_cooldown() is True


def test_a_refusal_with_no_exception_arms_the_cooldown_everywhere():
    """``note_gpu_oom`` outside an ``except`` block (a cushion refusal) is device-wide."""
    vram.note_gpu_oom()
    with stage_device_slot(_slot(), key=9105):
        assert vram._in_oom_cooldown() is True
