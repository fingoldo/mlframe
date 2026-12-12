"""The registered stage-cache release also returns the cupy pools' cached free blocks to the driver (on WDDM they are host commit)."""

import pytest

cp = pytest.importorskip("cupy")


def _cuda_usable() -> bool:
    """Whether a CUDA device is visible to cupy."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_usable(), reason="no CUDA device")

from mlframe.feature_selection.filters import _cache_release


def test_release_returns_free_blocks_and_keeps_live_arrays():
    """Free blocks of the default pool are released and counted; an array still in use keeps its memory and values."""
    pool = cp.get_default_memory_pool()
    live = cp.arange(1 << 20, dtype=cp.float32)
    dead = cp.empty(64 << 20, dtype=cp.uint8)
    del dead
    assert pool.free_bytes() >= 64 << 20
    freed = _cache_release.release_registered_caches()
    assert freed >= 64 << 20
    assert pool.free_bytes() == 0
    assert float(live[-1]) == float((1 << 20) - 1)


def test_releaser_is_registered():
    """The device-pool releaser is in the registry the family-start memory check runs."""
    assert _cache_release._release_cached_device_blocks in _cache_release._RELEASERS


@pytest.mark.parametrize("low_memory", [False, True])
def test_blocks_of_a_cache_dropped_after_the_pool_release_go_back_too(monkeypatch, low_memory):
    """A releaser registered after the pool releaser drops a device array: its block must not stay cached in the pool, on either release path."""
    pool = cp.get_default_memory_pool()
    held = {"a": cp.empty(32 << 20, dtype=cp.uint8)}

    def drop():
        """Drop the cached device array, reporting its bytes."""
        a = held.pop("a", None)
        return 0 if a is None else int(a.nbytes)

    monkeypatch.setattr(_cache_release, "_RELEASERS", [_cache_release._release_cached_device_blocks, drop])
    monkeypatch.setattr(_cache_release, "_COSTS", {_cache_release._release_cached_device_blocks: 0, drop: 1})
    if low_memory:
        monkeypatch.setattr(_cache_release, "host_memory", lambda: (0, 1 << 40))
        _cache_release.release_if_memory_low()
    else:
        _cache_release.release_registered_caches()
    assert "a" not in held, "the cache releaser did not run"
    assert pool.free_bytes() == 0
