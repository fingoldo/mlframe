"""The resident-operand cache allocates from a pool of its own unless ``MLFRAME_FE_RESIDENT_OWN_POOL`` turns that off."""

import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_resident_operands as ro


def test_cache_allocator_uses_own_pool_by_default_and_not_when_off(monkeypatch):
    """Default: the cache's arrays come from a dedicated pool; ``0`` leaves the caller's pool in charge."""
    monkeypatch.delenv("MLFRAME_FE_RESIDENT_OWN_POOL", raising=False)
    with ro._cache_allocator(cp):
        a = cp.zeros(1 << 16, dtype=cp.float32)
    own = ro._CACHE_POOL["pool"]
    assert own.used_bytes() >= a.nbytes
    del a
    monkeypatch.setenv("MLFRAME_FE_RESIDENT_OWN_POOL", "0")
    before = own.used_bytes()
    with ro._cache_allocator(cp):
        b = cp.zeros(1 << 16, dtype=cp.float32)
    assert own.used_bytes() == before
    del b
