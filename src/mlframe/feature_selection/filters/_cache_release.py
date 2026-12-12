"""Registry of the in-process caches of the FE stages that can be dropped when memory is needed.

Several stages keep results between calls (permutation blocks of the family gate, resample tables, column codes). They pay for themselves while memory is plentiful, but with every family on they
add up to gigabytes, and the memory-budget checks of the later stages (``_can_hoist_shared_buffer``) then refuse the fast batched paths and fall back to per-candidate loops. A stage registers a
function that drops its cache and returns the bytes it freed; the budget check releases the caches and asks again before it declines.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable

from mlframe.system import host_memory
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

_RELEASERS: "list[Callable[[], int]]" = []
#: rebuild cost of each releaser's cache (0: nothing is recomputed, 1: the default, 2: a recomputation of seconds and a device round trip); the low-memory release drops the cheap ones first
_COSTS: "dict[Callable[[], int], int]" = {}
_LOCK = threading.Lock()


def register_cache_releaser(release: "Callable[[], int]", rebuild_cost: int = 1) -> "Callable[[], int]":
    """Add ``release`` (drops a cache, returns the bytes freed) to the registry; returns it so it can be used as a decorator. ``rebuild_cost`` orders the low-memory release (cheapest first)."""
    with _LOCK:
        if release not in _RELEASERS:
            _RELEASERS.append(release)
        _COSTS[release] = int(rebuild_cost)
    return release


def _run_releaser(release: "Callable[[], int]") -> int:
    """Bytes freed by one releaser; a failing releaser must not break the memory check that called it."""
    try:
        return int(release() or 0)
    except Exception as exc:
        log_throttle(logger, "_cache_release.except_32", logging.INFO, "cache releaser %r failed: %s", release, exc)
        return 0


def release_registered_caches() -> int:
    """Run every registered releaser and return the bytes they report freed (0 when there was nothing to drop).

    The pools' free blocks go back to the driver last: a cache dropped after them returns its device arrays to the pools as free blocks, which then stayed cached (host commit on WDDM).
    """
    with _LOCK:
        releasers = [r for r in _RELEASERS if r is not _release_cached_device_blocks]
    freed = sum(_run_releaser(release) for release in releasers) + _run_releaser(_release_cached_device_blocks)
    if freed:
        logger.debug("released %.0f MB of stage caches under memory pressure", freed / 2**20)
    return freed


def _cupy_pools() -> list:
    """Every cupy memory pool of the process this package keeps: the default device and pinned pools, the stage-slot pools, the frame store's pool and the resident-operand pool (none
    when cupy was never imported: nothing to release, and the release must not import it)."""
    import sys

    cp = sys.modules.get("cupy")
    if cp is None:
        return []
    pools: list = []
    try:
        pools.append(cp.get_default_memory_pool())
        pools.append(cp.get_default_pinned_memory_pool())
    except Exception as exc:  # a stubbed or broken cupy: the package pools below may still be there
        logger.debug("default cupy pools unavailable (%s)", exc)
    for mod_name, attr in (("_fe_device_scheduler", "_SLOT_POOLS"), ("_fe_frame_device_store", "_POOL"), ("_fe_resident_operands", "_CACHE_POOL")):
        mod = sys.modules.get(f"{__package__}.{mod_name}")
        holder = getattr(mod, attr, None) if mod is not None else None
        if holder:
            pools.extend(v for v in list(holder.values()) if v is not None)
    return pools


def _release_cached_device_blocks() -> int:
    """Return the cached FREE blocks of every cupy pool to the driver (blocks in use are untouched); the bytes they held.

    On Windows (WDDM) every device byte a pool holds is also host commit (a 2 GB device allocation took 2.15 GB of the process commit), so the blocks the pools keep for reuse counted
    against the commit limit, which ran out mid-fit (free commit 0.7 GB) and five FE families were dropped with MemoryError on allocations down to 234 KB. Released before a family
    starts when free memory is low (``release_if_memory_low``)."""
    return sum(_release_pool_free_blocks(pool) for pool in _cupy_pools())


def _release_pool_free_blocks(pool: object) -> int:
    """The cached free bytes ``pool`` returned to the driver (0 when it cannot release: one pool must not stop the others; the pinned pool reports block counts only, so it is released but not counted)."""
    try:
        n = int(pool.free_bytes()) if hasattr(pool, "free_bytes") else 0  # type: ignore[attr-defined]
        pool.free_all_blocks()  # type: ignore[attr-defined]
        return n
    except Exception as exc:
        log_throttle(logger, "cache_release.pool_release_failed", logging.WARNING, "pool %r did not release its free blocks (%s); its cached bytes stay reserved", pool, exc)
        return 0


register_cache_releaser(_release_cached_device_blocks, rebuild_cost=0)


#: Free host RAM below which a family gate drops the registered stage caches before the family starts (an absolute floor: a share of the total would demand tens of GB free on a large host).
_LOW_FREE_BYTES = 4 * 1024**3
_PROBE_WARNED = False


def release_if_memory_low() -> int:
    """Drop the registered stage caches when the free host RAM is below the floor ``_LOW_FREE_BYTES``; returns the bytes freed (0 when memory is plentiful or unknown).

    The caches were released only when a budget check refused a fast path, so on a long frame they accumulated through the FE stages (about 1 GB after a 300000-row fit,
    several GB at 10 million rows) until the next large allocation failed; checked at every family start, they are dropped before the family needs the room."""
    try:
        available, _total = host_memory()
    except Exception as exc:  # no psutil: nothing is known about the free memory, keep the caches
        global _PROBE_WARNED
        if not _PROBE_WARNED:
            _PROBE_WARNED = True
            logger.warning("free-memory probe failed (%r); keeping the caches (reported once per process)", exc)
        return 0
    if available >= _LOW_FREE_BYTES:
        return 0
    # cheapest to rebuild first, and only until the floor is met again: dropping every cache at once threw away the basis expansion the next families read (229 MB, rebuilt six
    # times in a 100000 x 1000 fit at about 4 GB free, each rebuild a device pass and its read-back) when returning the pools' free blocks alone had restored the floor
    with _LOCK:
        releasers = sorted(_RELEASERS, key=lambda r: _COSTS.get(r, 1))
    freed = 0
    for release in releasers:
        freed += _run_releaser(release)
        if release is not _release_cached_device_blocks:
            freed += _run_releaser(_release_cached_device_blocks)  # the device arrays the dropped cache held are free pool blocks now: back to the driver too
        try:
            if host_memory()[0] >= _LOW_FREE_BYTES:
                break
        except Exception as exc:  # the probe worked a moment ago; without it, keep releasing
            logger.debug("free-memory probe failed between releases (%s: %s); releasing the next cache", type(exc).__name__, exc)
            continue
    if freed:
        log_throttle(logger, "_cache_release.low_memory", logging.INFO, "free RAM %.1f GB: released %.0f MB of stage caches before the next FE family", available / 1e9, freed / 2**20)
    return freed
