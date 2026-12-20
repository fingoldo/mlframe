"""Retry of a device step that ran out of pool memory: the pools' idle blocks are released and a concurrent stage gets a moment to let go, before the work falls to the host."""

from __future__ import annotations

import functools
import time
from contextvars import ContextVar
from typing import Any, Callable, TypeVar

T = TypeVar("T")

#: seconds slept after each failed attempt but the last
# literal-set-ok: back-off waits in seconds of the OOM retry, unrelated to the other tuples that share 0.2 and 0.8
_WAITS = (0.0, 0.2, 0.8)


def _release_pools(cp: Any) -> None:
    """Free the idle blocks of the stage pool and of the default pool."""
    from ._device_sort_safe import _current_pool

    for pool in (_current_pool(cp), cp.get_default_memory_pool()):
        if pool is not None:
            pool.free_all_blocks()


#: Idle pool bytes from which a host ``MemoryError`` is worth a retry: releasing them gives back that much host commit (see :func:`retryable_oom`).
_RELEASABLE_MIN_BYTES = 64 << 20


def _idle_pool_bytes() -> int:
    """The idle cached bytes of the calling thread's pool and of the default pool (0 without cupy)."""
    try:
        import cupy as cp

        from ._device_sort_safe import _current_pool

        pools = {id(p): p for p in (_current_pool(cp), cp.get_default_memory_pool()) if p is not None}
        return sum(int(p.free_bytes()) for p in pools.values())
    except Exception as exc:  # no cupy or no pool information: nothing to release  # audit-exempt: broad_except_swallow -- the probe answers 0 and the error takes its usual route, logged at debug level
        import logging

        logging.getLogger(__name__).debug("idle pool bytes unreadable (%s: %s)", type(exc).__name__, exc)
        return 0


def retryable_oom(exc: BaseException) -> bool:
    """Whether a release of the device pools and a retry can cure ``exc``: cupy's out-of-memory, or a host ``MemoryError`` while the pools hold at least ``_RELEASABLE_MIN_BYTES`` of idle blocks.
    On Windows every idle block a device pool caches is host commit too: a 9 MB host array of a 100000 x 10000 fit failed beside gigabytes of idle pool blocks, and its block of the honest null
    went to the host path. Without idle blocks a host ``MemoryError`` takes the caller's own fallback at once."""
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    return isinstance(exc, MemoryError) and _idle_pool_bytes() >= _RELEASABLE_MIN_BYTES


def _attempt(cp: Any, fn: Callable[[], T]) -> "tuple[bool, T | None]":
    """``(True, result)``, or ``(False, None)`` when ``fn`` ran out of memory in a way a release of the pools can cure (:func:`retryable_oom`; the pools are released)."""
    try:
        return True, fn()
    except MemoryError as exc:  # cupy's OutOfMemoryError is a MemoryError too
        if not retryable_oom(exc):
            raise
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


#: the share of the device room the block sizing may use in the current call: a retried call narrows it, and :func:`~._device_budget.fit_items` reads it
_ROOM_SCALE: ContextVar[float] = ContextVar("mlframe_oom_room_scale", default=1.0)


def room_scale() -> float:
    """1.0 normally; below 1.0 inside a call that is being retried after an out-of-memory (every block sizing in it takes that share of its room)."""
    return _ROOM_SCALE.get()


#: retries still available to the innermost :func:`oom_resilient` call (0 outside one, and in its last attempt)
_LEFT: ContextVar[int] = ContextVar("mlframe_oom_retries_left", default=0)

#: True inside an :func:`oom_resilient` call: a nested one then makes a single attempt under the enclosing call's scale and retry count instead of its own retry loop
_ACTIVE: ContextVar[bool] = ContextVar("mlframe_oom_resilient_active", default=False)


def is_device_oom(exc: BaseException) -> bool:
    """Whether ``exc`` is cupy's device or pool out-of-memory error: recoverable (the context stays healthy, a later call may fit), unlike a launch fault that poisons the context and is what a GPU circuit
    breaker is for. A breaker tripped on an out-of-memory sent every later call of its path to the host after one collision with a concurrent stage."""
    try:
        import cupy as cp

        return isinstance(exc, cp.cuda.memory.OutOfMemoryError)
    except Exception as probe_exc:  # no cupy, or a cupy that cannot name its own error classes (a poisoned context): not the recoverable kind  # audit-exempt: broad_except_swallow -- the probe answers False and the caller trips its breaker as before
        import logging

        logging.getLogger(__name__).debug("out-of-memory probe failed (%s: %s); not the recoverable kind", type(probe_exc).__name__, probe_exc)
        return False


def release_after_oom() -> None:
    """Free the idle blocks of the stage pool and of the default pool after an out-of-memory, so the next call starts from them; never raises."""
    try:
        import cupy as cp

        _release_pools(cp)
    except Exception as exc:  # best-effort cleanup, the host path runs either way  # audit-exempt: broad_except_swallow -- a failed release leaves only cached blocks behind and is logged at debug level
        import logging

        logging.getLogger(__name__).debug("freeing the device pools after an out-of-memory failed: %s", exc)


def reraise_oom(exc: BaseException) -> None:
    """First line of a host-fallback ``except``: raises ``exc`` again when it is an out-of-memory a release of the pools can cure (:func:`retryable_oom`) and an enclosing :func:`oom_resilient` call
    still has an attempt left, so the retry sees it; otherwise returns and the fallback goes on to the host."""
    if _LEFT.get() > 0 and retryable_oom(exc):
        raise exc


def _scaled_attempt(cp: Any, fn: Callable[..., T], scale: float, left: int, args: tuple, kwargs: dict) -> "tuple[bool, T | None]":
    """One call of ``fn`` with the room scale ``scale`` and ``left`` retries after it: ``(True, result)``, or ``(False, None)`` after an out-of-memory (pools released)."""
    scale_token, left_token, active_token = _ROOM_SCALE.set(scale), _LEFT.set(left), _ACTIVE.set(True)
    try:
        return True, fn(*args, **kwargs)
    except MemoryError as exc:
        if not retryable_oom(exc):
            raise
        if not isinstance(exc, cp.cuda.memory.OutOfMemoryError):
            import logging

            logging.getLogger(__name__).info("host out of memory inside a device step (%s); releasing the device pools and retrying with smaller blocks", exc)
        _release_pools(cp)
        return False, None
    finally:
        _ACTIVE.reset(active_token)
        _LEFT.reset(left_token)
        _ROOM_SCALE.reset(scale_token)


def oom_resilient(fn: Callable[..., T]) -> Callable[..., T]:
    """Decorator for a device entry point that otherwise falls to the host on an out-of-memory. Its host-fallback ``except`` calls :func:`reraise_oom` first; the call is then repeated after a release of the pools,
    a short wait and with every block sizing narrowed to a half, a quarter of its room. The last attempt swallows the error in the entry point's own way (the host fallback).
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> T:
        """Run ``fn`` with the narrowing retries."""
        try:
            import cupy as cp
        except ImportError:
            return fn(*args, **kwargs)
        if _ACTIVE.get():
            # Nested in another oom_resilient call: one attempt under its scale and retry count. Its own loop here multiplied the attempts (4 x 4 device runs, each
            # sized for a near-full device, before the host fallback) and a fit on a shared GPU sat in these retries for over ten minutes.
            return fn(*args, **kwargs)
        base, last = room_scale(), len(_WAITS) - 1
        for k, wait in enumerate(_WAITS):
            done, res = _scaled_attempt(cp, fn, base / (2**k), last - k, args, kwargs)
            if done:
                return res  # type: ignore[return-value]
            time.sleep(wait)
        active_token = _ACTIVE.set(True)  # the final attempt: nested calls take their host fallback (no retries are left) instead of retrying on their own
        try:
            return fn(*args, **kwargs)
        finally:
            _ACTIVE.reset(active_token)

    return wrapper
