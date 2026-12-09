"""Retry of a device step that ran out of pool memory: the pools' idle blocks are released and a concurrent stage gets a moment to let go, before the work falls to the host."""

from __future__ import annotations

import time
from typing import Any, Callable, TypeVar

T = TypeVar("T")

#: seconds slept after each failed attempt but the last
_WAITS = (0.0, 0.2, 0.8)


def _release_pools(cp: Any) -> None:
    """Free the idle blocks of the stage pool and of the default pool."""
    from ._device_sort_safe import _current_pool

    for pool in (_current_pool(cp), cp.get_default_memory_pool()):
        if pool is not None:
            pool.free_all_blocks()


def _attempt(cp: Any, fn: Callable[[], T]) -> "tuple[bool, T | None]":
    """``(True, result)``, or ``(False, None)`` when ``fn`` ran out of device memory (the pools are released)."""
    try:
        return True, fn()
    except cp.cuda.memory.OutOfMemoryError:
        _release_pools(cp)
        return False, None


def retry_after_oom(cp: Any, fn: Callable[[], T]) -> T:
    """``fn()``, retried after a release of the pools and a short wait when it raises ``OutOfMemoryError``; the last attempt's error propagates."""
    for wait in _WAITS:
        done, res = _attempt(cp, fn)
        if done:
            return res  # type: ignore[return-value]
        time.sleep(wait)
    return fn()
