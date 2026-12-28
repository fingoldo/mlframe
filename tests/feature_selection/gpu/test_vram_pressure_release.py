"""A dispatch that cannot get its VRAM cushion first takes the bytes back from the device caches; a sizing probe never does."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_gpu_vram as V
from mlframe.feature_selection.filters._device_budget import with_margin
from mlframe.feature_selection.filters import _fe_resident_operands as R

try:
    _HAS_DEVICE = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    _HAS_DEVICE = False
pytestmark = pytest.mark.skipif(not _HAS_DEVICE, reason="needs a CUDA device")

GB = 1 << 30


class _FakeCard:
    """A device whose free memory the test controls: ``memGetInfo`` reads it and a cache that releases raises it by the bytes it really gives back."""

    def __init__(self, monkeypatch, free: int, total: int) -> None:
        self.free, self.total = free, total
        monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (self.free, self.total))
        monkeypatch.setattr(V, "_own_pool_free_bytes", lambda: 0)
        monkeypatch.setattr(V, "_release_own_pool", lambda: None)


@pytest.fixture(autouse=True)
def _extra_free_floor(monkeypatch):
    """The extra free floor is 1 GB for these tests, so the cushion the cases are built around exists (the default is 0)."""
    monkeypatch.setenv("MLFRAME_FE_GPU_MIN_FREE_MB", "1024")


def _only(monkeypatch, releasers: dict) -> None:
    """Replace the registered caches with ``releasers`` for the test."""
    monkeypatch.setattr(V, "_PRESSURE_RELEASERS", dict(releasers))


def test_caches_release_before_a_supplied_probe_is_declined(monkeypatch):
    """With 100 MB too little above the cushion a 200 MB request is declined unless the caches give back enough: the cache is asked for the missing bytes and the answer follows the memory the device really gained."""
    total = 4 * GB
    cushion = V._cushion_bytes(total)
    card = _FakeCard(monkeypatch, cushion - (100 << 20), total)
    asked = []

    def release(want: int) -> int:
        """A cache that gives back 800 MB."""
        asked.append(want)
        card.free += 800 << 20
        return 800 << 20

    _only(monkeypatch, {"c": release})
    assert V.fe_gpu_has_vram_cushion(200 << 20, free_b=card.free, total_b=total) is True
    assert asked == [with_margin(200 << 20) + (100 << 20)]


def test_a_cache_whose_bytes_never_reach_the_device_leaves_the_dispatch_declined(monkeypatch):
    """A cache that reports bytes dropped for arrays a reader still holds frees nothing on the device: the answer stays False (the device is read again, the report is not trusted)."""
    total = 4 * GB
    card = _FakeCard(monkeypatch, V._cushion_bytes(total), total)
    _only(monkeypatch, {"c": lambda want: GB})
    assert V.fe_gpu_has_vram_cushion(GB, free_b=card.free, total_b=total) is False


def test_the_next_cache_is_asked_when_the_first_freed_too_little(monkeypatch):
    """The caches are asked in turn until the device has the room."""
    total = 4 * GB
    card = _FakeCard(monkeypatch, V._cushion_bytes(total), total)
    calls = []

    def first(want: int) -> int:
        """Frees 10 MB."""
        calls.append("a")
        card.free += 10 << 20
        return 10 << 20

    def second(want: int) -> int:
        """Frees what is wanted."""
        calls.append("b")
        card.free += want
        return want

    _only(monkeypatch, {"a": first, "b": second})
    assert V.fe_gpu_has_vram_cushion(300 << 20, free_b=card.free, total_b=total) is True
    assert calls == ["a", "b"]


def test_a_sizing_probe_does_not_take_the_caches_memory(monkeypatch):
    """``sizing=True`` asks what fits; the caches are left alone."""
    total = 4 * GB
    card = _FakeCard(monkeypatch, V._cushion_bytes(total), total)
    called = []
    _only(monkeypatch, {"c": lambda want: called.append(want) or (GB)})
    assert V.fe_gpu_has_vram_cushion(GB, free_b=card.free, total_b=total, sizing=True) is False
    assert not called


def test_resident_cache_evicts_the_coldest_first_and_reports_the_bytes(monkeypatch):
    """The resident-operand cache drops its coldest entries until the wanted bytes are met and keeps the hot ones."""
    R._FE_RESIDENT_OPERANDS.clear()
    R._RESIDENT_BYTES[0] = 0
    monkeypatch.setattr(R, "_may_grow", lambda cp_, nbytes, share=0, **_kwargs: True)
    monkeypatch.setattr(R, "_resident_bytes_budget", lambda _cp: 10**10)
    mine = [np.full(250_000, float(i)) for i in range(5)]  # 2 MB each
    for i, a in enumerate(mine):
        R.resident_operand(a, ("p", i))
    R.resident_operand(mine[0], ("p", 0))  # the first becomes the hottest
    freed = R._release_under_pressure(3 * 2_000_000)
    assert freed >= 6_000_000
    assert len(R._FE_RESIDENT_OPERANDS) == 2
    assert R.resident_cached(mine[0]) is not None  # the hot one stayed
    R._FE_RESIDENT_OPERANDS.clear()
    R._RESIDENT_BYTES[0] = 0
