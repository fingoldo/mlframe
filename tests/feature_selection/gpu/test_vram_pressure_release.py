"""A dispatch that cannot get its VRAM cushion first takes the bytes back from the device caches; a sizing probe never does."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_gpu_vram as V
from mlframe.feature_selection.filters import _fe_resident_operands as R

try:
    _HAS_DEVICE = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    _HAS_DEVICE = False
pytestmark = pytest.mark.skipif(not _HAS_DEVICE, reason="needs a CUDA device")

GB = 1 << 30


def _only(monkeypatch, releasers: dict) -> None:
    """Replace the registered caches with ``releasers`` for the test."""
    monkeypatch.setattr(V, "_PRESSURE_RELEASERS", dict(releasers))


def test_caches_release_before_a_supplied_probe_is_declined(monkeypatch):
    """With 0.5 GB free of 4 GB (cushion 1 GB when the card is that small) a 0.2 GB request is declined unless the caches give back enough: the cache is asked for the missing bytes and the answer follows what it freed."""
    asked = []

    def release(want: int) -> int:
        """A cache that frees 800 MB."""
        asked.append(want)
        return 800 << 20

    _only(monkeypatch, {"c": release})
    total = 4 * GB
    cushion = V._cushion_bytes(total)
    free = cushion - (100 << 20)
    assert V.fe_gpu_has_vram_cushion(200 << 20, free_b=free, total_b=total) is True
    missing = (200 << 20) + cushion - free  # less whatever idle blocks our own pools held, which are counted as free first
    assert len(asked) == 1 and 0 < asked[0] <= missing and missing - asked[0] < (64 << 20)


def test_a_cache_that_frees_too_little_leaves_the_dispatch_declined(monkeypatch):
    """When the caches free less than is missing the answer stays False."""
    _only(monkeypatch, {"c": lambda want: 1 << 20})
    total = 4 * GB
    assert V.fe_gpu_has_vram_cushion(2 * GB, free_b=V._cushion_bytes(total), total_b=total) is False


def test_a_sizing_probe_does_not_take_the_caches_memory(monkeypatch):
    """``sizing=True`` asks what fits; the caches are left alone."""
    called = []
    _only(monkeypatch, {"c": lambda want: called.append(want) or (GB)})
    total = 4 * GB
    assert V.fe_gpu_has_vram_cushion(GB, free_b=V._cushion_bytes(total), total_b=total, sizing=True) is False
    assert not called


def test_resident_cache_evicts_the_coldest_first_and_reports_the_bytes(monkeypatch):
    """The resident-operand cache drops its coldest entries until the wanted bytes are met and keeps the hot ones."""
    R._FE_RESIDENT_OPERANDS.clear()
    R._RESIDENT_BYTES[0] = 0
    monkeypatch.setattr(R, "_may_grow", lambda cp_, nbytes, share=0: True)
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
