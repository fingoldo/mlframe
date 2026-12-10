"""The registered stage-cache release also returns the cupy pools' cached free blocks to the driver (on WDDM they are host commit)."""

import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover - no device
    pytest.skip("no CUDA device", allow_module_level=True)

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
