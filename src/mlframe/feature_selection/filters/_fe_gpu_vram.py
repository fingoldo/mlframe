"""Centralized ABSOLUTE VRAM-cushion guard + memory-pool cap for the MRMR / FE GPU (cupy) paths.

Motivation (confirmed on a live 1M wellbore run, 2026-07-05): the 4 GB GTX 1050 Ti sat at ~322 MiB
free / 4094 during a fit. MRMR's cupy pool had NO ``set_limit`` cap so it grew unbounded and ate the card, and every existing VRAM guard only computed a
RELATIVE ``min(1536MB, free_b * 0.5)`` cushion AFTER the pool had already consumed the device. On a near-full / SHARED card (concurrent pytest, autocad-mcp also
on the GPU) the next kernel launch then faulted (``cudaErrorLaunchFailure``), which the GPU-FE try/excepts silently fell back to CPU - the root cause of CMI /
pair-MI running on CPU.

Two mechanisms, both a pure ADD (they only TIGHTEN when the GPU may be used, never loosen):

* ``fe_gpu_has_vram_cushion(bytes_needed)`` - cheap absolute-cushion gate to call per-dispatch. Returns ``False`` (route CPU) whenever ``free - bytes_needed``
  would drop below an ABSOLUTE cushion, so no kernel is launched on a near-full card. Permissive (``True``) when cupy is not importable, so non-GPU hosts are
  entirely unaffected; fails closed (``False``) when ``memGetInfo`` itself raises.
* ``ensure_fe_gpu_pool_limit()`` - ONCE per process, cap MRMR's OWN default memory pool to a fraction of total VRAM (default 0.6) so it cannot consume the whole
  device and starve concurrent processes / the next launch. On exhaustion cupy raises ``OutOfMemoryError`` which the existing GPU-FE try/excepts already catch ->
  graceful CPU fallback.

STRICT-vs-cushion decision (documented, deliberate): ``MLFRAME_FE_GPU_STRICT`` may force PAST the conservative SIZE / crossover gates (a size threshold being
conservative does not imply OOM), but it does NOT bypass this cushion. A cushion violation means REAL out-of-memory risk on a contended card; forcing a launch
there would fault, not "diagnose". So the cushion is checked UNCONDITIONALLY, before and independent of any STRICT override.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

from mlframe.utils.log_throttle import log_throttle
from ._device_budget import with_margin
import os
import sys
import threading
import time

logger = logging.getLogger(__name__)

# Extra MB that must stay free beside what a dispatch needs. Default 0: a dispatch is judged from the bytes it needs (plus the margin of ``_device_budget.with_margin``, a tenth and 5 MB)
# against the memory that is free now, never from a share of the card (a fixed gigabyte is a quarter of a 4 GB card and declined a 43 MiB dispatch with 1063 MiB free). Env-overridable per host.
_DEFAULT_MIN_FREE_MB = 0

# Cap MRMR's OWN cupy default pool to this fraction of TOTAL device memory so it leaves headroom for
# concurrent processes / the model / the next kernel launch. Env-overridable per host.
_DEFAULT_POOL_FRACTION = 0.6

# Set once ``ensure_fe_gpu_pool_limit`` has (attempted to) install the pool cap. Idempotent guard.
_POOL_LIMIT_DONE = False
_POOL_LIMIT_LOCK = threading.Lock()

# GPU11-13's shared "device pool is tight" circuit breaker. A resident-GPU call can hit the SAME out-of-memory wall dozens of times in a row with byte-identical
# numbers (measured: a single failed cupy allocation attempt costs 18.7-35.0 ms - the pool's own free-block search/defragmentation runs before raising, so even a
# REFUSED attempt is not free). Any caller that just saw a device OOM (or a cushion refusal) calls ``note_gpu_oom()``; for a short cooldown afterward,
# ``fe_gpu_has_vram_cushion`` short-circuits to ``False`` WITHOUT even probing ``memGetInfo`` - the pool cannot usefully free up faster than that window, so
# skipping straight to the host fallback for every candidate in the cooldown is strictly cheaper than re-probing (and re-attempting) each one. Monotonic, not
# wall-clock, so a clock step cannot extend or shorten the window. A miss (no active cooldown) costs one lock-free float read.
#
# An ``OutOfMemoryError`` that hits the limit of a stage slot's private pool says that slot is full, not the device: it arms a cooldown for the threads that allocate
# from that pool only. A cooldown for every thread there sent the other stages' device work to the host for 2 s at a time while the card had room (the slow mode of
# the 100000x1000 fit: rank binning in one slot ran out of its share six times and the cushion checks of the other stages declined for the whole stage).
_OOM_COOLDOWN_S = 2.0
_DEVICE_SCOPE = "device"
# id-key-ok: the pool keys are slot pools kept in _fe_device_scheduler._SLOT_POOLS for the life of the process, so an id is never reused by another pool
_last_oom_at: "dict[Any, float]" = {}
_oom_lock = threading.Lock()


def _oom_scope(exc: "BaseException | None") -> Any:
    """``id`` of the stage slot pool whose own limit ``exc`` hit, ``_DEVICE_SCOPE`` for any other failure (a device-wide out-of-memory, a refusal, no exception)."""
    if exc is None or "limit set to" not in str(exc):
        return _DEVICE_SCOPE
    try:
        import cupy as cp

        if not isinstance(exc, cp.cuda.memory.OutOfMemoryError):
            return _DEVICE_SCOPE
        pool = current_memory_pool(cp)
        from ._fe_device_scheduler import _SLOT_POOLS, _SLOT_POOLS_LOCK

        with _SLOT_POOLS_LOCK:
            in_slot = any(p is pool for p in _SLOT_POOLS.values())
        return id(pool) if in_slot else _DEVICE_SCOPE
    except Exception as scope_exc:  # an unreadable pool keeps the device-wide cooldown, the stricter answer
        logger.debug("note_gpu_oom: pool of the failure unreadable (%s); device-wide cooldown", scope_exc)
        return _DEVICE_SCOPE


def note_gpu_oom() -> None:
    """Record that a GPU allocation just failed (an ``OutOfMemoryError`` or a cushion refusal): for the next ``MLFRAME_FE_GPU_OOM_COOLDOWN_S`` seconds (default 2.0),
    ``fe_gpu_has_vram_cushion`` declines immediately without probing the device, so other call sites stop paying for a doomed allocation attempt the moment any ONE
    of them has already discovered the pool is tight. Called from an ``except`` block, the exception being handled sets the scope: one that hit a stage slot pool's
    own limit arms the cooldown of that pool's threads only."""
    key = _oom_scope(sys.exc_info()[1])
    with _oom_lock:
        _last_oom_at[key] = time.monotonic()


def _in_oom_cooldown() -> bool:
    """Whether a GPU OOM/refusal was noted within the active cooldown window."""
    try:
        cooldown = float(os.environ.get("MLFRAME_FE_GPU_OOM_COOLDOWN_S", _OOM_COOLDOWN_S))
    except (ValueError, TypeError) as _exc:
        logger.warning("_in_oom_cooldown fell back to its default cooldown after %s", type(_exc).__name__)
        cooldown = _OOM_COOLDOWN_S
    if cooldown <= 0.0:
        return False
    with _oom_lock:
        last = _last_oom_at.get(_DEVICE_SCOPE, float("-inf"))  # id-key-ok: the pool keys are slot pools kept for the life of the process (_SLOT_POOLS)
        slot_noted = len(_last_oom_at) > (1 if _DEVICE_SCOPE in _last_oom_at else 0)
    if slot_noted:
        try:
            import cupy as cp

            pool_key = id(current_memory_pool(cp))
            with _oom_lock:
                last = max(last, _last_oom_at.get(pool_key, float("-inf")))  # id-key-ok: a slot pool lives for the process, so its id is never reused
        except Exception as exc:  # no readable pool: only the device-wide cooldown applies
            logger.debug("_in_oom_cooldown: calling thread's pool unreadable (%s)", exc)
    return (time.monotonic() - last) < cooldown


def _min_free_mb() -> int:
    """Absolute free-VRAM floor in MB from ``MLFRAME_FE_GPU_MIN_FREE_MB`` (default ``_DEFAULT_MIN_FREE_MB``, 0: the floor is a measured decline, never a share of the card)."""
    try:
        return int(os.environ.get("MLFRAME_FE_GPU_MIN_FREE_MB", _DEFAULT_MIN_FREE_MB))
    except (ValueError, TypeError) as _exc:
        logger.warning("_min_free_mb fell back to its default after %s", type(_exc).__name__)
        return _DEFAULT_MIN_FREE_MB


def _pool_fraction() -> float:
    """Own-pool cap fraction from ``MLFRAME_FE_GPU_POOL_FRACTION`` (default 0.6)."""
    try:
        frac = float(os.environ.get("MLFRAME_FE_GPU_POOL_FRACTION", _DEFAULT_POOL_FRACTION))
    except (ValueError, TypeError) as _exc:
        logger.warning("_pool_fraction fell back to its default after %s", type(_exc).__name__)
        return _DEFAULT_POOL_FRACTION
    # Clamp to a sane (0, 1] range; a nonsense value must not disable the cap or over-cap.
    if not (0.0 < frac <= 1.0):
        return _DEFAULT_POOL_FRACTION
    return frac


def _warn_cushion_refused(free_b: int, bytes_needed: int, total_b: int) -> None:
    """Say, at WARNING, that a GPU dispatch was refused for lack of free VRAM and runs on the CPU instead (at most five times per process).

    The refusal used to be silent, so a fit that ran its FE on the CPU because another process held the card looked the same as one that ran on the GPU, and the two
    can select differently."""
    note_gpu_oom()  # a real refusal informs the shared cooldown for every OTHER internal-probe caller in this process.
    mib = 1024 * 1024
    asker = _asking_site()
    log_throttle(
        logger,
        "fe_gpu_vram_cushion_refused",
        logging.WARNING,
        "GPU path declined for lack of free VRAM: %d MiB free, %d MiB needed, %d MiB cushion required (device total %d MiB), asked by %s; this dispatch runs on the CPU. "
        "Free the card or lower MLFRAME_FE_GPU_MIN_FREE_MB to allow it.",
        int(free_b) // mib,
        int(bytes_needed) // mib,
        _cushion_bytes(int(total_b)) // mib,
        int(total_b) // mib,
        asker,
    )


def _asking_site() -> str:
    """``module:function:line`` of the nearest caller outside this module (the dispatch that asked for the memory), ``"?"`` when the frames cannot be read."""
    try:
        frame: Any = sys._getframe(1)
        while frame is not None and frame.f_globals.get("__name__") == __name__:
            frame = frame.f_back
        if frame is None:
            return "?"
        return f"{frame.f_globals.get('__name__', '?')}:{frame.f_code.co_name}:{frame.f_lineno}"
    except Exception as exc:  # best-effort: a diagnostic must never break the refusal path
        log_throttle(logger, "fe_gpu_vram_caller_site", logging.DEBUG, "caller site unreadable (%s: %s)", type(exc).__name__, exc)
        return "?"


def _cushion_bytes(total_b: int) -> int:
    """The absolute cushion floor in bytes for a device with ``total_b`` total VRAM - shared by ``fe_gpu_has_vram_cushion`` and ``ensure_fe_gpu_pool_limit`` so both
    mechanisms agree on ONE definition of "the reserved headroom" instead of each independently choosing a fraction that could, in combination, exceed total device
    memory on a small card (see ``ensure_fe_gpu_pool_limit``'s docstring for why the two must be computed jointly)."""
    return _min_free_mb() * 1024 * 1024


def _own_pools(cp: Any) -> list:
    """Every cupy memory pool this process allocates from, each once: the default pool, the pool behind the calling thread's allocator and the private pools of the FE stage slots.

    The device free memory that ``memGetInfo`` reports counts the idle cached blocks of all of them as used. Inside a concurrent stage the allocations go to a slot pool, so the default pool alone holds
    nothing to give back and a cushion check that only looked at it declined with 1.1-1.3 GB free."""
    pools = [cp.get_default_memory_pool(), current_memory_pool(cp)]
    try:
        from ._fe_device_scheduler import _SLOT_POOLS, _SLOT_POOLS_LOCK

        with _SLOT_POOLS_LOCK:
            pools.extend(_SLOT_POOLS.values())
    except Exception as exc:
        logger.debug("fe_gpu_has_vram_cushion: stage slot pools unreadable: %s", exc)
    unique: list = []
    seen: set = set()
    for pool in pools:
        if id(pool) not in seen:
            seen.add(id(pool))
            unique.append(pool)
    return unique


def _own_pool_free_bytes() -> int:
    """Bytes our cupy pools (default and stage slots) hold cached and unused (0 when cupy is missing or a pool cannot be read)."""
    try:
        import cupy as cp

        return int(sum(int(p.free_bytes()) for p in _own_pools(cp)))
    except Exception as exc:
        log_throttle(logger, "_fe_gpu_vram.except_116", logging.INFO, "cupy pool free bytes unreadable (%r); 0", exc)
        return 0


# Device caches that can give their bytes back on demand (the resident operands, the frame store): ``name -> fn(bytes_wanted) -> bytes_freed``, tried in registration order. A cache entry is a bet that a later reader
# will find the array; when a later dispatch cannot get its cushion, the entries go before the dispatch is declined, so what a cache holds never costs a route (a refusal at the pair stage moved 3 GB through the host).
_PRESSURE_RELEASERS: "dict[str, Callable[[int], int]]" = {}
_PRESSURE_HELD: "dict[str, Callable[[], int]]" = {}
_PRESSURE_LOCK = threading.Lock()


def register_pressure_release(name: str, release: "Callable[[int], int]", held: "Callable[[], int] | None" = None) -> None:
    """Register (or replace) the cache ``name``: ``release(bytes_wanted)`` evicts its coldest entries until about that many bytes are freed and returns the bytes it freed; ``held()`` gives the
    device bytes the cache holds and could give back (its entries and its private pool's idle blocks)."""
    with _PRESSURE_LOCK:
        _PRESSURE_RELEASERS[name] = release
        if held is not None:
            _PRESSURE_HELD[name] = held


def cache_held_bytes(lock: Any, counter: "list[int]", pool_holder: dict) -> int:
    """The ``held()`` of a device cache: the bytes of its entries (``counter[0]``) and the idle blocks of its private pool (``pool_holder["pool"]``), read under its ``lock``."""
    with lock:
        pool = pool_holder.get("pool")
        return int(counter[0]) + (int(pool.free_bytes()) if pool is not None else 0)


def device_reclaimable_bytes() -> int:
    """Device bytes the fit holds but would give a dispatch that needs them: the idle blocks of our pools and what the device caches hold (they evict under pressure, see ``_relieve_pressure``). 0 without cupy.

    ``memGetInfo`` counts all of it as used. The stage planner logs it beside its room; it does not plan with it (``_fe_plan._machines.VRAM_CUSHION_BYTES`` says why)."""
    with _PRESSURE_LOCK:
        helds = list(_PRESSURE_HELD.items())
    return int(_own_pool_free_bytes() + sum(_held_of(name, held) for name, held in helds))


def _held_of(name: str, held: "Callable[[], int]") -> int:
    """``held()`` of the cache ``name``, 0 when it cannot say (a cache that cannot report counts as holding nothing)."""
    try:
        return max(0, int(held()))
    except Exception as exc:  # best-effort: the figure is a diagnostic
        log_throttle(logger, f"pressure_held.{name}", logging.INFO, "device cache %s could not report its bytes (%s: %s)", name, type(exc).__name__, exc)
        return 0


_PEAK_REQUEST = [0]  # the largest ``bytes_needed`` a dispatch (not a sizing probe) was granted above the cushion in this process


def peak_request_bytes() -> int:
    """The largest amount a dispatch was granted above the cushion so far: the headroom a cache should leave for the next one."""
    return _PEAK_REQUEST[0]


def _relieve_pressure(bytes_needed: int, free_b: int, total_b: int) -> int:
    """Evict cache entries for a dispatch that needs ``bytes_needed`` above the cushion and has ``free_b`` free. A cache says how many bytes it dropped, but a dropped array that something still reads frees
    nothing, so after each cache the pools' idle blocks go back to the device and the free memory is read again; the caches are asked in turn until it reaches the target. Returns the bytes the device gained.
    """
    try:
        import cupy as cp
    except ImportError:  # no cupy: no cache of ours holds device memory
        return 0
    target = with_margin(bytes_needed) + _cushion_bytes(int(total_b))
    if target <= int(free_b):
        return 0
    with _PRESSURE_LOCK:
        releasers = list(_PRESSURE_RELEASERS.items())
    start = int(cp.cuda.runtime.memGetInfo()[0])  # the caller's figure is its own probe; only what the device gains from here on counts
    free_now = int(free_b)
    for name, release in releasers:
        if free_now >= target:
            break
        try:
            release(target - free_now)
        except Exception as exc:  # a cache that cannot release is skipped; the dispatch is declined as before if nothing else frees
            log_throttle(logger, f"pressure_release.{name}", logging.WARNING, "device cache %s could not release memory under pressure (%s: %s)", name, type(exc).__name__, exc)
            continue
        _release_own_pool()
        free_now = int(free_b) + max(0, int(cp.cuda.runtime.memGetInfo()[0]) - start)
    gained = max(0, free_now - int(free_b))
    if gained > 0:
        logger.info("device caches gave back %d MB for a dispatch that needed %d MB above the cushion (%d MB free before)", gained >> 20, int(bytes_needed) >> 20, int(free_b) >> 20)
    return gained


def _release_own_pool() -> None:
    """Give the cached unused blocks of our pools (default and stage slots) back to the device."""
    try:
        import cupy as cp

        for pool in _own_pools(cp):
            pool.free_all_blocks()
    except Exception as exc:
        logger.debug("fe_gpu_has_vram_cushion: releasing the pool blocks failed: %s", exc)


def fe_gpu_has_vram_cushion(bytes_needed: int = 0, *, free_b: "int | None" = None, total_b: "int | None" = None, sizing: bool = False) -> bool:
    """Is there enough FREE VRAM to safely launch a GPU-FE kernel needing ``bytes_needed`` extra bytes?

    Returns ``free_b >= with_margin(bytes_needed) + cushion`` where ``with_margin`` adds a tenth and 5 MB to the bytes the dispatch needs and ``cushion`` is the extra ``MLFRAME_FE_GPU_MIN_FREE_MB`` (default 0).
    The question is the absolute free memory against what the dispatch needs, never a share of the card; unlike the
    existing relative ``free_b * 0.5`` caps which are computed only AFTER the pool already ate the card.

    Cheap (one ``memGetInfo``); safe to call per-dispatch. PERMISSIVE (returns ``True``) whenever cupy is not importable, so non-GPU hosts are unaffected. A
    ``memGetInfo`` that raises fails CLOSED (returns ``False``, with a throttled warning): free memory cannot be read, so uploading would be blind.

    ``free_b``/``total_b``: pass the caller's OWN already-probed ``memGetInfo()`` result to skip this function's internal probe entirely (e.g.
    ``_cmi_cuda._should_use_cuda`` already queries ``memGetInfo`` for its relative cap just above this call - probing twice per dispatch is redundant). Either both
    or neither must be given; a partial pair falls back to probing (never silently mixes a stale value).

    ``sizing=True``: the caller is only searching for the largest batch that fits (it asks again with a smaller one on ``False``). A refusal then is an answer, not a failure: no warning, no shared
    OOM cooldown (which would send the other stages' real dispatches to the CPU), and another site's cooldown does not make the answer ``False``.

    Also lazily installs the own-pool cap on first call (see ``ensure_fe_gpu_pool_limit``).

    A dispatch that is granted (not a sizing probe) raises ``peak_request_bytes`` to its size: the headroom the resident caches leave. A refused one runs on the host and
    keeps no room on the card (every refused 1.2 GB admission of the 100000 x 10000 fit used to stay the caches' reserve for the rest of the process, and they placed
    nothing); a permissive answer without cupy measured nothing."""
    ok, measured = _cushion_decision(int(bytes_needed), free_b, total_b, sizing)
    if ok and measured and not sizing and bytes_needed > _PEAK_REQUEST[0]:
        _PEAK_REQUEST[0] = int(bytes_needed)
    return ok


def _cushion_decision(bytes_needed: int, free_b: "int | None", total_b: "int | None", sizing: bool) -> "tuple[bool, bool]":
    """``(answer, measured)`` of :func:`fe_gpu_has_vram_cushion`: ``measured`` is False when no free memory figure decided it (no cupy, a cooldown, a failed probe)."""
    caller_supplied_probe = free_b is not None and total_b is not None
    if not caller_supplied_probe:
        # GPU11-13 circuit breaker: skip the probe ENTIRELY while another call site's recent OOM/refusal is still within its cooldown - the pool cannot usefully recover
        # faster than that window, so a fresh memGetInfo here would almost certainly repeat the same decline at the same (non-trivial) per-attempt cost.
        # Caller-supplied-probe calls are deliberately NOT short-circuited here: that path's return value must stay a pure function of its own free_b/total_b arguments
        # (see the docstring's no-reprobe contract, and the fix this depends on).
        if not sizing and _in_oom_cooldown():
            log_throttle(
                logger, "fe_gpu_vram_cooldown_decline", logging.DEBUG,
                "fe_gpu_has_vram_cushion: declining without probing - another call site noted a GPU "
                "OOM/refusal within the last %.1fs cooldown.", _OOM_COOLDOWN_S,
            )
            return False, False
        try:
            import cupy as cp
        except ImportError as _exc:  # - no cupy: non-GPU host, stay permissive (caller's other gates decide)
            logger.debug("fe_gpu_has_vram_cushion fell back to its default after %s", type(_exc).__name__)
            return True, False
        # Lazily cap our own pool so even the first cushion probe benefits from headroom.
        ensure_fe_gpu_pool_limit()
        try:
            free_b, total_b = cp.cuda.runtime.memGetInfo()
        except Exception as exc:
            # Fail CLOSED. This guard exists to stop an OOM on a small card under contention -- a recurring condition in this project -- and returning True is the value that
            # ALLOWS the upload, so failing open removed the protection at precisely the moment the device is unhealthy enough that `memGetInfo` itself cannot answer.
            # Refusing the GPU path costs a slower host computation; allowing it costs the process. `ImportError` above still returns True, correctly: no cupy means no GPU
            # upload to guard.
            log_throttle(
                logger,
                "fe_gpu_vram_probe_failed",
                logging.WARNING,
                "fe_gpu_has_vram_cushion: memGetInfo failed (%s: %s); refusing the GPU path rather than uploading "
                "blind onto a device whose free memory cannot be read.",
                type(exc).__name__,
                exc,
            )
            note_gpu_oom()
            return False, False
    else:
        # Caller already probed; still ensure the pool cap is installed (idempotent, no extra memGetInfo).
        ensure_fe_gpu_pool_limit()
    assert free_b is not None and total_b is not None  # guaranteed by the two branches above
    cushion_b = _cushion_bytes(total_b)
    if int(free_b) >= with_margin(bytes_needed) + cushion_b:
        return True, True
    # The caller supplied its OWN probe (already did its own memGetInfo, possibly for a different
    # purpose -- see the docstring's redundant-probe-avoidance rationale). Honor that value exactly:
    # the caller owns the decision to probe or not, and this function must be a pure function of the inputs it was given, not silently do a competing live re-probe
    # behind the caller's back (test_fe_gpu_vram_cushion_no_reprobe.py's whole point: "independent of any internal memGetInfo probe" once free_b/total_b are
    # supplied).
    if caller_supplied_probe:
        # The caller's free figure counts the blocks our own pool keeps cached as used. When those cached-free blocks would bring the device to the cushion, release them (they are ours and
        # idle) and allow the dispatch: observed with 2.4 GB of pool total, 0.4 GB in use and 885 MiB free, every dispatch of the caller was declined to the CPU for the rest of the fit.
        pool_free = _own_pool_free_bytes()
        if pool_free > 0 and (int(free_b) + pool_free) >= with_margin(bytes_needed) + cushion_b:
            _release_own_pool()
            return True, True
        if not sizing:
            gained = _relieve_pressure(bytes_needed, int(free_b) + pool_free, int(total_b))
            if gained > 0 and (int(free_b) + pool_free + gained) >= with_margin(bytes_needed) + cushion_b:
                return True, True
            _warn_cushion_refused(free_b, bytes_needed, total_b)
        return False, True
    # ``memGetInfo``'s free counts blocks RETAINED by our own cupy pool as used - after a few FE stages the pool can hold most of the card in internally-FREE blocks
    # (instantly reusable by the next cupy alloc, invisible to memGetInfo). Observed live (wellbore 100k): free=0.52GB of 4GB with the pool holding the rest, causing
    # a 0.16GB batch_pair_mi upload to be REJECTED and the whole batched pair-MI to fall off the full-resident path. Before declining, release the pool's free blocks
    # back to the device (a no-op for blocks actually in use) and re-probe - the check is then exact, with no fragmentation assumptions. The re-cudaMalloc cost this
    # trades away only occurs where the alternative was rejecting the GPU path outright. Only reachable when THIS function did its own internal probe (free_b/total_b
    # were not supplied), since a caller-supplied probe returns immediately above.
    try:
        import cupy as cp
        if _own_pool_free_bytes() > 0:
            _release_own_pool()
            free_b2, total_b2 = cp.cuda.runtime.memGetInfo()
        else:
            free_b2, total_b2 = free_b, total_b
        ok = bool(int(free_b2) >= with_margin(bytes_needed) + _cushion_bytes(int(total_b2)))
        if not ok and not sizing and _relieve_pressure(bytes_needed, int(free_b2), int(total_b2)) > 0:
            free_b2, total_b2 = cp.cuda.runtime.memGetInfo()
            ok = bool(int(free_b2) >= with_margin(bytes_needed) + _cushion_bytes(int(total_b2)))
    except Exception as exc:
        logger.warning("fe_gpu_has_vram_cushion: pool free_all_blocks/re-probe failed (%s); declining", exc)
        note_gpu_oom()
        return False, False
    if not ok and not sizing:
        _warn_cushion_refused(free_b2, bytes_needed, total_b2)
    return ok, True


def ensure_fe_gpu_pool_limit() -> bool:
    """ONCE per process, cap the cupy default memory pool to a fraction of total VRAM.

    So MRMR's OWN pool cannot exceed the device and always leaves headroom for concurrent processes / the model / the next launch. The requested
    ``MLFRAME_FE_GPU_POOL_FRACTION`` (default 0.6) is JOINTLY Bounded against the absolute cushion floor: the effective cap is ``min(pool_fraction, (total -
    cushion) / total)`` - computed from the SAME ``_cushion_bytes`` the per-dispatch cushion check uses - so ``pool_cap_bytes + cushion_bytes`` never exceeds total
    device memory BY CONSTRUCTION. Before this fix the two fractions were chosen independently (0.6 pool + up-to-0.5-of-total cushion): on any card at/below ~2x the
    absolute cushion floor (~2 GB at the 1 GB default) their SUM exceeded 100% of total VRAM, i.e. the policy's own arithmetic guaranteed self-conflict regardless
    of the actual workload - not just empirically fine on the 4 GB reference card.

    Idempotent (module-level ``_POOL_LIMIT_DONE`` flag); logs once at INFO. On exhaustion cupy raises ``OutOfMemoryError`` which the existing GPU-FE try/excepts
    catch -> graceful CPU. No-op (returns ``False``) when cupy is unavailable or any step raises."""
    global _POOL_LIMIT_DONE
    if _POOL_LIMIT_DONE:  # fast path, no lock
        return False
    with _POOL_LIMIT_LOCK:
        if _POOL_LIMIT_DONE:  # re-check under the lock (double-checked init)
            return False
        _POOL_LIMIT_DONE = True  # set first (still under lock): a failed attempt must not retry every dispatch
    try:
        import cupy as cp
    except ImportError as _exc:  # - no cupy: nothing to cap
        logger.debug("ensure_fe_gpu_pool_limit fell back to its default after %s", type(_exc).__name__)
        return False
    try:
        requested_frac = _pool_fraction()
        try:
            free0_b, total_b = cp.cuda.runtime.memGetInfo()
        except Exception as e:
            logger.warning("cp.cuda.runtime.memGetInfo() failed, treating total VRAM as 0: %s", e)
            free0_b, total_b = 0, 0
        frac = requested_frac
        if total_b > 0:
            cushion_frac = _cushion_bytes(total_b) / total_b
            frac = max(0.0, min(requested_frac, 1.0 - cushion_frac))
            # The device is rarely empty: the display and other applications already hold part of it (0.75 GB of 4 GB here). A cap taken from the TOTAL then lets the pool grow until the
            # device shows less free memory than the cushion, and every later dispatch is declined (observed: 634 MiB free against a 1024 MiB cushion, the rest of the fit on the CPU). The pool is
            # still empty when this runs, so the memory free NOW is what it can have while the cushion stays satisfiable.
            # The cap from the memory free at the first dispatch (``MLFRAME_FE_GPU_POOL_CAP_FROM_FREE=1``) is off by default: whatever held the device at that
            # instant fixed the cap for the whole fit (735 MB of a 4 GB card in one 500000-row fit, 13 out-of-memory fallbacks to the host), and the cushion check above
            # already releases the pool's cached free blocks before it declines a dispatch, which is what the snapshot cap was guarding against.
            if free0_b > 0 and os.environ.get("MLFRAME_FE_GPU_POOL_CAP_FROM_FREE", "0").strip() == "1":
                room_frac = (int(free0_b) - _cushion_bytes(total_b)) / total_b
                if room_frac >= 0.1:
                    frac = min(frac, room_frac)
        cp.get_default_memory_pool().set_limit(fraction=frac)
        if total_b > 0:
            logger.info(
                "fe_gpu_pool: capped cupy default pool at fraction=%.2f (~%d MiB of %d MiB total; "
                "jointly bounded against the VRAM cushion, requested fraction was %.2f)",
                frac, int(total_b * frac) // (1024 * 1024), total_b // (1024 * 1024), requested_frac,
            )
        else:  # - logging detail only
            logger.info("fe_gpu_pool: capped cupy default pool at fraction=%.2f", frac)
        return True
    except Exception as exc:
        log_throttle(logger, "_fe_gpu_vram.ensure_fe_gpu_pool_limit", logging.WARNING, "fe_gpu_pool: set_limit failed (%s); pool uncapped", exc)
        return False


def _reset_fe_gpu_pool_limit_flag() -> None:
    """Test hook: re-arm the once-per-process pool-cap guard so a fresh ``ensure_...`` call runs again."""
    global _POOL_LIMIT_DONE
    _POOL_LIMIT_DONE = False


def _reset_gpu_oom_cooldown() -> None:
    """Test hook: clear the GPU11-13 OOM cooldown so one test's decline cannot bleed into another's."""
    with _oom_lock:
        _last_oom_at.clear()


def fe_gpu_bytes_above_cushion() -> "int | None":
    """Bytes a GPU allocation may take right now while the device keeps its cushion (``None`` without cupy; 0 when the free memory cannot be read).

    A SIZING reading for callers that split a job into blocks: the idle cached blocks of our own pools are released first (``memGetInfo`` counts them as used), then the free memory is read once. Unlike
    ``fe_gpu_has_vram_cushion`` it neither consults nor starts the OOM cooldown: a halving search through that check began with a refusal that set the cooldown, after which every smaller size was declined
    without a look at the device and the feature-major pair-MI kernel gave up on a card with room for hundreds of its columns."""
    try:
        import cupy as cp
    except ImportError as _exc:
        logger.debug("fe_gpu_bytes_above_cushion: no cupy (%s)", type(_exc).__name__)
        return None
    ensure_fe_gpu_pool_limit()
    try:
        if _own_pool_free_bytes() > 0:
            _release_own_pool()
        free_b, total_b = cp.cuda.runtime.memGetInfo()
    except Exception as exc:
        log_throttle(logger, "fe_gpu_bytes_above_cushion_probe", logging.WARNING, "fe_gpu_bytes_above_cushion: memGetInfo failed (%s: %s); no GPU budget", type(exc).__name__, exc)
        return 0
    return max(0, int(free_b) - _cushion_bytes(int(total_b)))


__all__ = [
    "fe_gpu_has_vram_cushion",
    "fe_gpu_bytes_above_cushion",
    "ensure_fe_gpu_pool_limit",
    "staging_block_bytes",
]


def current_memory_pool(cp: Any) -> Any:
    """The memory pool the calling thread allocates from: the private pool of a stage slot inside ``stage_device_slot``, the default pool otherwise. Room checks must read this pool, not the default one: a
    slot's limit is a fraction of the default pool's, and a block sized against the default pool does not fit the slot."""
    pool = getattr(cp.cuda.get_allocator(), "__self__", None)
    return pool if isinstance(pool, cp.cuda.MemoryPool) else cp.get_default_memory_pool()


def pool_room_bytes(cp: Any) -> int:
    """Bytes the calling thread's memory pool can still hand out: the smaller of the device's free memory plus the pool's cached blocks, and the pool limit minus what is in use (a stage slot's private pool
    has a limit of its own, which the device's free memory does not show). 0 when the memory cannot be read."""
    try:
        pool = current_memory_pool(cp)
        free_device = int(cp.cuda.runtime.memGetInfo()[0]) + int(pool.free_bytes())
        limit = int(pool.get_limit())
        return int(free_device if limit <= 0 else min(free_device, max(0, limit - int(pool.used_bytes()))))
    except Exception as exc:
        log_throttle(logger, "_fe_gpu_vram.pool_room", logging.INFO, "pool room unreadable (%r); 0", exc)
        return 0


def staging_block_bytes(cp: Any, cap: int) -> int:
    """Bytes of one staging block of a host-to-device upload: ``cap``, or the largest block that fits, with its margin, what the calling thread's pool can still hand out when that is smaller (so a stage under a small pool,
    or on a nearly full card, stages in smaller blocks instead of asking for the fixed size). ``cap`` when the room cannot be read."""
    from ._device_budget import fit_bytes

    room = pool_room_bytes(cp)
    return int(cap) if room <= 0 else max(1, min(int(cap), fit_bytes(room) // 4))


def pool_column_block(cp: Any, n_rows: int, *, bytes_per_column_row: int, min_block: int, fallback: int, what: str, max_block: "int | None" = None, slack: float = 1.0) -> int:
    """Columns per launch such that a block's temporaries (``bytes_per_column_row`` per row of a column), with their margin, fit what the memory pool can still
    hand out (the smaller of the device's free memory plus the pool's cached bytes, and the pool limit minus its used bytes); at least ``min_block`` and, when given, at
    most ``max_block``. ``fallback`` is returned when the device's memory cannot be read; ``what`` names the caller in that debug line."""
    try:
        pool = current_memory_pool(cp)
        free_device = int(cp.cuda.runtime.memGetInfo()[0]) + int(pool.free_bytes())
        limit = int(pool.get_limit())
        room = free_device if limit <= 0 else min(free_device, max(0, limit - int(pool.used_bytes())))
    except Exception as exc:
        logger.debug("%s: free memory unknown (%s); small blocks", what, exc)
        return fallback
    from ._device_budget import fit_bytes

    width = fit_bytes(room) // max(1, int(bytes_per_column_row * slack) * max(1, n_rows))
    if max_block is not None:
        width = min(max_block, width)
    return int(max(min_block, width))
