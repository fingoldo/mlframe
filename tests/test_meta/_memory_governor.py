"""Keeps the parse caches of the meta-tests inside the memory the host has free right now.

Every meta-test scans the same few thousand modules, and a parsed module costs about 40 bytes per source character (mlframe: 81 MB of ``src`` and ``tests`` is 2.6 GB of trees and
3.2 GB with the node tables), in EVERY pytest process: xdist workers share no memory. Holding all of them for the whole session put one process at 5.2 GB and two workers at
more than the 8 GB some hosts have free. A tree that is not kept is parsed again by the next gate that wants it, so the cost of a small budget is time, not correctness.

Rules, in order:

* ``MLFRAME_META_CACHE_MB`` set: that many megabytes per process for all parse caches, half to the meta-tests' own caches and half to the parse cache of py_ci_shared (``0`` or negative: no limit).
* otherwise ``DEFAULT_CAP_BYTES`` per process, and never more than the share of the memory that is free now: ``(available - reserve) / workers``, asked of the OS at most every
  couple of seconds and reduced by what this process kept since the last answer, so a burst of parses cannot overshoot a stale reading.
* free memory below the reserve: every registered cache is dropped at once and nothing is kept until memory returns.
* ``MLFRAME_META_ASSUME_FREE_MB`` set: the OS answer is replaced by that much free memory at process start, reduced by this process's growth since.
* memory of the host unknown (no ``psutil``): ``DEFAULT_CAP_BYTES`` alone.

A tree is kept while it fits and is never evicted to make room for another one: gates scan the corpus in the same order, and an LRU smaller than the corpus misses every file on every pass.
"""

from __future__ import annotations

import gc
import os
import sys
import time
from collections.abc import Callable
from typing import Optional

#: Resident bytes per source character of a parsed module with its source text and node tables (measured on mlframe: 2.6 GB of trees for 81 MB of source, 3.2 GB with the tables).
BYTES_PER_SOURCE_CHAR = 40
#: Per-process limit of all parse caches together on any host: parsing a file again costs less than holding the whole repository, however much memory is free.
DEFAULT_CAP_BYTES = 512 * 2**20
#: Memory left to the rest of the host: never planned into the caches.
RESERVE_BYTES = 1 * 2**30
#: How often the OS is asked for free memory (``psutil.virtual_memory`` costs about 2 ms on Windows).
RECHECK_SECONDS = 2.0

_clearers: list[Callable[[], None]] = []
_kept_ids: set[int] = set()
_held = 0
_kept_since_check = 0
_last_check = float("-inf")
_last_available: Optional[int] = None


def register(clear: Callable[[], None]) -> None:
    """Add a cache's clear function; ``release_all`` calls it when memory runs short."""
    _clearers.append(clear)


def workers() -> int:
    """Pytest processes that share this host's memory: the xdist worker count, 1 outside xdist."""
    try:
        return max(1, int(os.environ.get("PYTEST_XDIST_WORKER_COUNT") or 1))
    except ValueError:
        return 1


def explicit_budget_bytes() -> Optional[int]:
    """``MLFRAME_META_CACHE_MB`` in bytes: ``None`` when unset, ``0`` for no limit."""
    raw = os.environ.get("MLFRAME_META_CACHE_MB", "").strip()
    if not raw:
        return None
    try:
        mb = int(raw)
    except ValueError:
        return None
    return max(0, mb) * 2**20


_first_rss: Optional[int] = None


def _assumed_free_bytes() -> Optional[int]:
    """``MLFRAME_META_ASSUME_FREE_MB``: behave as on a host with that much free memory when this process started (a way to check a small host on a big one)."""
    raw = os.environ.get("MLFRAME_META_ASSUME_FREE_MB", "").strip()
    return int(raw) * 2**20 if raw.isdigit() else None


def audit_workers_cap() -> Optional[int]:
    """``PY_CI_SHARED_AUDIT_MAX_WORKERS`` for the pool the code audit starts, only on a simulated small host (None otherwise).

    py_ci_shared sizes that pool from the real free memory, which a simulation does not change; each worker holds about 2 GiB once it has scanned the corpus.
    """
    assumed = _assumed_free_bytes()
    if assumed is None:
        return None
    return max(1, (assumed - RESERVE_BYTES) // (2 * 2**30))


def give_back_heap() -> None:
    """Return the memory a heavy test has freed to the operating system.

    A serial code-audit scan leaves about 3 GB of freed heap in the process, resident until something trims it, so every later test of the session runs that much higher.
    """
    import ctypes
    import gc

    release_all()
    gc.collect()
    try:
        if sys.platform == "win32":
            # Without the argument types the 64-bit process handle is cut to an int and the call does nothing.
            ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            ctypes.windll.psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            ctypes.windll.psapi.EmptyWorkingSet(ctypes.windll.kernel32.GetCurrentProcess())
        else:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # best-effort: no libc / psapi to ask, the memory is then returned when the process exits
        return


def _start_rss() -> int:
    """Resident size of this process the first time it was asked."""
    global _first_rss
    if _first_rss is None:
        import psutil

        _first_rss = psutil.Process().memory_info().rss
    return _first_rss


def _available_bytes() -> Optional[int]:
    """Free physical memory, asked of the OS at most every ``RECHECK_SECONDS`` and reduced by what was kept since."""
    global _last_check, _last_available, _kept_since_check
    now = time.monotonic()
    if now - _last_check >= RECHECK_SECONDS:
        _last_check = now
        _kept_since_check = 0
        try:
            import psutil

            assumed = _assumed_free_bytes()
            if assumed is None:
                _last_available = int(psutil.virtual_memory().available)
            else:
                _last_available = assumed - max(0, psutil.Process().memory_info().rss - _start_rss())
        except ImportError:
            _last_available = None
    if _last_available is None:
        return None
    return _last_available - _kept_since_check


def parse_cache_share_mb() -> int:
    """Megabytes the parse cache of py_ci_shared may hold in this process, in the unit of its ``PY_CI_SHARED_PARSE_CACHE_MB``: ``0`` for no limit.

    Half of ``DEFAULT_CAP_BYTES`` (the other half is the meta-tests' own caches), less when this process's share of the memory free now is smaller, at least 128 MB.
    """
    explicit = explicit_budget_bytes()
    if explicit is not None:
        return 0 if explicit == 0 else max(128, explicit // 2**20 // 2)
    available = _available_bytes()
    share = DEFAULT_CAP_BYTES if available is None else min(DEFAULT_CAP_BYTES, (available - RESERVE_BYTES) // workers())
    return max(128, share // 2 // 2**20)


def held_bytes() -> int:
    """Bytes the registered caches are estimated to hold."""
    return _held


def mark_kept(obj: object) -> None:
    """Record that ``obj`` is held by a cache and already paid for, so a second cache that only points into it is charged for its own table."""
    _kept_ids.add(id(obj))


def is_kept(obj: object) -> bool:
    """Whether ``obj`` was recorded by ``mark_kept`` and not released since."""
    return id(obj) in _kept_ids


def release_all() -> None:
    """Drop every registered cache and give the memory back."""
    global _held, _kept_since_check
    for clear in _clearers:
        clear()
    _kept_ids.clear()
    _held = 0
    _kept_since_check = 0
    gc.collect()


def may_keep(cost_bytes: int) -> bool:
    """Whether an object of ``cost_bytes`` may be added to a cache now; when it may, it is counted as held."""
    global _held, _kept_since_check
    explicit = explicit_budget_bytes()
    if explicit is not None:
        allowed = explicit == 0 or _held + cost_bytes <= explicit // 2  # the other half is the parse cache of py_ci_shared
    else:
        available = _available_bytes()
        if available is not None and available < RESERVE_BYTES and _held:
            release_all()
        allowed = _held + cost_bytes <= DEFAULT_CAP_BYTES // 2  # the other half is the parse cache of py_ci_shared
        if available is not None:
            allowed = allowed and cost_bytes <= (available - RESERVE_BYTES) // workers()
    if allowed:
        _held += cost_bytes
        _kept_since_check += cost_bytes
    return allowed
