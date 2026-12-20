"""Device sorts that cannot abort the process when the memory pool is short.

cupy sorts through thrust. A thrust temporary allocation that does not fit a memory pool with a hard limit (the default pool under
``ensure_fe_gpu_pool_limit``, a stage slot pool under FE stage concurrency) raises a C++ ``bad_alloc`` inside the allocator callback, and the
process terminates (``Fatal Python error: Aborted``) instead of the ``OutOfMemoryError`` every GPU path catches to take its host twin. Here the
pool behind the current allocator is checked first (its limit and the device's free memory), then the sort's room is reserved through the pool
under the pool's lock (``sort_room``): a short pool or device raises a cupy ``OutOfMemoryError`` in Python, before thrust runs.

The lock (``_pool_lock``) is this module's own: it orders the sorts of one pool against each other, not the other code allocating from that pool.
So the reserved block is not released before the sort: it stays allocated for the whole sort and serves every allocation the pool can no longer
serve (``_ReserveBacked``), and a thread allocating from the same pool outside this module cannot take the room thrust's temporaries need.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, Optional, TypeVar, cast

from mlframe.utils.log_throttle import log_throttle

from ._device_budget import with_margin

logger = logging.getLogger(__name__)

#: Bytes a thrust sort of ``a`` along an axis needs beyond ``a``: a copy of the values, int64 indices, int64 segment keys, the int64 result and cub's scratch.
#: Measured peaks (pool high-water, result included): 40 B per element for an axis-0 argsort of (100000, 40) in float64 and in float32 alike, 24 B for a 1-D
#: float64 argsort; the estimate covers the largest (a float32 matrix under the old 2 x nbytes + 24 B estimate got 32 B and thrust aborted the fit).
_INDEX_BYTES = 8
_SCRATCH_MARGIN = 1 << 20


def _sort_need_bytes(a: Any) -> int:
    """Upper estimate of the device memory a sort or argsort of ``a`` allocates."""
    return 2 * int(a.nbytes) + 4 * int(a.size) * _INDEX_BYTES + _SCRATCH_MARGIN


def value_sort_need_bytes(a: Any, in_place: bool) -> int:
    """Upper estimate of the device memory the library's value sort of the 1-D array ``a`` allocates: the radix sort's alternate buffer (``a.sort()``), plus the copy ``cupy.sort`` returns.
    Measured pool peaks: 1.03 times ``a.nbytes`` in place and 2.03 times as a copy (uint64, float32, double, int32, 1 to 16.7 million elements), where :func:`_sort_need_bytes` reserves an
    argsort's 5.8 times (800 MB for the 134 MB of keys of a device MDLP screen block, a fresh device allocation for every block once the pool's cached blocks are released)."""
    nbytes = int(a.nbytes)
    return (1 if in_place else 2) * nbytes + nbytes // 16 + _SCRATCH_MARGIN


def _current_pool(cp: Any) -> Optional[Any]:
    """The memory pool behind the current thread's allocator (a stage slot pool or the default pool), or ``None`` when it is not a cupy pool."""
    alloc = cp.cuda.get_allocator()
    pool = getattr(alloc, "__self__", None)
    if isinstance(pool, _ReserveBacked):  # inside ``sort_room``: the pool the room was reserved in
        pool = pool.pool
    return pool if isinstance(pool, cp.cuda.MemoryPool) else None


class _ReserveBacked:
    """The allocator of a sort inside :func:`sort_room`: the reserved block first, the pool when the block is used up.

    A pool short of room makes thrust's temporary allocation fail inside its C++ callback, which aborts the process. The block ``sort_room`` reserved is the sort's
    room: its copies, indices and thrust's temporaries are carved from it through a private pool laid over it (a block freed by one step of the sort, one vector of a
    per-vector sort, is reused by the next), so the sort peaks inside the room it reserved, not beside it. A result carved from the block keeps the block alive until
    the result is freed: :func:`detached` moves a result that outlives the sort into the pool."""

    def __init__(self, cp: Any, pool: Any, hold: Any) -> None:
        self.cp = cp
        self.pool = pool
        self._carver = _Carver(cp, hold)
        # the private pool holds the carver, not this object: a pool holding a bound method of its owner is a reference cycle, and the block stayed allocated until the
        # cyclic garbage collector ran (a scan of column blocks then held every block's room at once)
        self._spare = cp.cuda.MemoryPool(self._carver.carve)

    def release(self) -> None:
        """Drop the private pool's cached pieces and keep this allocator while results carved from the block live (see :data:`_LIVE_ROOMS`)."""
        self._spare.free_all_blocks()
        with _LIVE_ROOMS_LOCK:
            if self._in_use():
                _LIVE_ROOMS.append(self)
        _sweep_live_rooms()

    def _in_use(self) -> bool:
        """Whether a piece of the block is still handed out."""
        return int(self._spare.used_bytes()) > 0

    def malloc(self, size: int) -> Any:
        """``size`` bytes from the reserved block, or from the pool when the block is used up (a sort larger than its estimate)."""
        try:
            return self._spare.malloc(size)
        except self.cp.cuda.memory.OutOfMemoryError:  # best-effort: a sort larger than the block's estimate takes the rest from the pool, the same memory a sort without the block uses
            return self.pool.malloc(size)

    def holds(self, arr: Any) -> bool:
        """Whether the device array ``arr`` lives in the reserved block."""
        data = getattr(arr, "data", None)
        ptr = int(getattr(data, "ptr", 0) or 0)
        return self._carver.base <= ptr < self._carver.base + self._carver.cap


#: The allocators of finished sorts whose results still live in their reserved block. A cupy pool owns the memory of the pieces it hands out (a piece's ``PooledMemory``
#: holds the pool only weakly): a private pool collected while a result carved from it lived gave the block back to the device pool under that result, and the next
#: allocation overwrote it. Each sort drops the entries whose pieces are all freed.
_LIVE_ROOMS: "list[_ReserveBacked]" = []
_LIVE_ROOMS_LOCK = threading.Lock()


def _sweep_live_rooms() -> None:
    """Drop the kept allocators none of whose pieces is handed out any more: their blocks go back to the device pool."""
    with _LIVE_ROOMS_LOCK:
        _LIVE_ROOMS[:] = [r for r in _LIVE_ROOMS if r._in_use()]


class _Carver:
    """The pieces of a reserved block, handed out in order to the private pool of :class:`_ReserveBacked`."""

    def __init__(self, cp: Any, hold: Any) -> None:
        self.cp = cp
        self.owner = hold.data.mem
        self.base = int(hold.data.ptr)
        self.cap = int(hold.nbytes)
        self.used = 0

    def carve(self, size: int) -> Any:
        """A fresh piece of the block, or cupy's ``OutOfMemoryError`` when the block is used up.

        The piece is its own memory object at its own address (the pool keeps the ``mem`` of what its allocator returns and adds no offset, so an offset pointer into
        the block would hand every piece the block's start); the reserved block is its owner and stays allocated while any piece lives."""
        step = -(-int(size) // 512) * 512
        if self.used + step > self.cap:
            raise self.cp.cuda.memory.OutOfMemoryError(int(size), self.cap - self.used, self.cap)
        piece = self.cp.cuda.UnownedMemory(self.base + self.used, step, self.owner)
        self.used += step
        return self.cp.cuda.MemoryPointer(piece, 0)


def detached(room: "_ReserveBacked | None", arr: Any) -> Any:
    """``arr``, moved into the pool when it lives in the block ``room`` reserved (after the ``sort_room`` block that yielded ``room``): a sort's result then no longer
    keeps the whole reserved block, several times its size, allocated. A device-to-device copy; when the pool has no room for it the result stays where it is."""
    if room is None or not room.holds(arr):
        return arr
    try:
        moved = room.cp.empty_like(arr)  # outside ``sort_room`` the current allocator is the pool's again
    except room.cp.cuda.memory.OutOfMemoryError:  # best-effort: the result stays valid in the block, which only stays allocated longer
        return arr
    room.cp.copyto(moved, arr)
    return moved


def _room(cp: Any, pool: Any) -> int:
    """Bytes a new allocation can still get: the room under the pool's limit (if it has one), and at most the device's free memory plus the pool's
    cached free blocks (other processes or pools can fill the device while the pool's own limit still has room)."""
    free_dev, _total = cp.cuda.runtime.memGetInfo()
    room = int(free_dev)
    if pool is not None:
        room += int(pool.free_bytes())
        limit = int(pool.get_limit())
        if limit > 0:
            room = min(room, limit - int(pool.used_bytes()))
    return room


def release_cached_blocks(cp: Any, min_bytes: int = 64 << 20) -> None:
    """Return the calling thread's pool's cached FREE blocks to the driver when they total at least ``min_bytes`` (blocks in use are untouched). On Windows (WDDM) every cached device block is also host
    commit: a column-block twin that left 1.4 GB in the pool after a call took the host's commit headroom (a 500000-row fit was killed for free commit under 1 GB) and the next stage's allocations
    paged; releasing at the end of the call gives the commit back at the price of one cudaMalloc per block on the next call."""
    pool = _current_pool(cp)
    if pool is not None and int(pool.free_bytes()) >= int(min_bytes):
        pool.free_all_blocks()


def releases_cached_blocks(fn: Any) -> Any:
    """Decorator: ``release_cached_blocks`` after every call of ``fn`` (whether it returned, declined or raised), for the column-block device twins whose blocks are large and short-lived."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        """Call ``fn``, then return the pool's cached free blocks to the driver."""
        try:
            return fn(*args, **kwargs)
        finally:
            try:
                import cupy as cp

                release_cached_blocks(cp)
            except Exception as exc:  # no device: nothing was cached
                logger.debug("releases_cached_blocks: nothing released (%s)", exc)

    return wrapper


def device_room(cp: Any) -> int:
    """Bytes the calling thread's allocations can still get: the room under the limit of the pool behind its allocator (a stage slot's pool or the default one) and the device's free memory plus
    that pool's cached free blocks. Block sizes for streamed device work should be taken from this, not from the device-wide free memory: a concurrent stage runs under a fraction of the card.
    """
    return _room(cp, _current_pool(cp))


_EXCLUSIVE_LOCKS: "dict[int, tuple[Any, threading.RLock]]" = {}
_EXCLUSIVE_GUARD = threading.Lock()


def _exclusive_lock(pool: Any) -> "threading.RLock":
    """One re-entrant lock per memory pool (the entry keeps the pool alive, so its ``id`` cannot be reused while the entry lives)."""
    with _EXCLUSIVE_GUARD:
        entry = _EXCLUSIVE_LOCKS.get(id(pool))
        if entry is None or entry[0] is not pool:
            entry = _EXCLUSIVE_LOCKS[id(pool)] = (pool, threading.RLock())
        return entry[1]


_F = TypeVar("_F", bound=Callable[..., Any])


def device_exclusive(fn: _F) -> _F:
    """Run ``fn`` with the calling thread's memory pool to itself.

    A streamed device routine sizes its column blocks from :func:`device_room` at its start. Several threads of one pool doing that at once (the auto scorer's resample threads) each take the
    whole room for themselves, ask for about twice what is there together and fall back to the host kernels one after the other: 500000 x 1000 lost the device KSG, the tail dependence and the
    binning of the candidate pool to out-of-memory this way while the card was 40 % used. The device runs their kernels one after another on the default stream anyway, so taking turns costs
    nothing but the host work between launches; the lock is re-entrant, so a routine that calls another decorated one does not wait for itself."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        """``fn`` under the pool's exclusive lock."""
        try:
            import cupy as cp

            pool = _current_pool(cp)
        except Exception as exc:  # no cupy, so nothing shares a device to serialise
            logger.debug("device exclusive: no usable cupy pool, running unserialised: %s", exc)
            return fn(*args, **kwargs)
        if pool is None:
            return fn(*args, **kwargs)
        with _exclusive_lock(pool):
            return fn(*args, **kwargs)

    return cast(_F, wrapper)


_POOL_LOCKS: "dict[int, tuple[Any, threading.Lock]]" = {}
_POOL_LOCKS_GUARD = threading.Lock()


def _pool_lock(pool: Any) -> "threading.Lock":
    """One lock per memory pool: threads that allocate from the same pool take turns between reserving a sort's room and the sort itself.

    The entry holds the pool itself, so its ``id`` cannot be reused by another pool while the entry lives, and a lookup checks identity."""
    with _POOL_LOCKS_GUARD:
        entry = _POOL_LOCKS.get(id(pool))
        if entry is None or entry[0] is not pool:
            entry = _POOL_LOCKS[id(pool)] = (pool, threading.Lock())
        return entry[1]


def _trace_sort(cp: Any, a: Any, pool: Any, need: int) -> None:
    """Append one line per device sort to the file named by ``MLFRAME_SORT_ROOM_TRACE`` (shape, dtype, estimated need, device and pool room, allocator type, thread): a process that
    aborts inside thrust leaves the sort that killed it as the last line. Off (one dict lookup) when the variable is unset."""
    path = os.environ.get("MLFRAME_SORT_ROOM_TRACE", "").strip()
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(
                f"{time.time():.3f} thread={threading.get_ident()} shape={tuple(a.shape)} dtype={a.dtype} need={need} room={_room(cp, pool)} "
                f"pool={'none' if pool is None else (int(pool.used_bytes()), int(pool.total_bytes()), int(pool.get_limit()))} allocator={type(cp.cuda.get_allocator()).__name__}\n"
            )
    except OSError as exc:
        log_throttle(logger, "_device_sort_safe.trace", logging.WARNING, "sort trace file %s not writable: %s", path, exc)


@contextlib.contextmanager
def sort_room(a: Any, need: "Optional[int]" = None) -> "Iterator[_ReserveBacked | None]":
    """Hold room for a sort of ``a`` in the current pool for the duration of the block, or raise cupy's ``OutOfMemoryError``. ``need``: the bytes to hold (:func:`_sort_need_bytes` when
    ``None``, which covers any sort or argsort of ``a``; :func:`value_sort_need_bytes` for the library's 1-D value sort).

    A free-memory check alone races: under FE stage concurrency another thread allocated between the check and thrust's own allocation, and
    thrust aborted the process (warm 100k fits, three cascades). Here the need is allocated through the pool (a short pool raises the ordinary
    ``OutOfMemoryError`` there) and released at once, so the block stays cached in the pool for thrust's temporaries; the pool's lock keeps the
    other threads of the same pool from taking it before the sort ran."""
    import cupy as cp

    need = _sort_need_bytes(a) if need is None else int(need)
    ensure_sort_headroom(a, need)
    pool = _current_pool(cp)
    _trace_sort(cp, a, pool, need)
    if pool is None:
        yield None
        return
    with _pool_lock(pool):
        hold = None
        for attempt in range(2):  # the first OOM frees the pool's cached blocks and retries once; a second OOM is real and propagates
            try:
                hold = cp.empty(need, dtype=cp.uint8)
                break
            except cp.cuda.memory.OutOfMemoryError:
                if attempt:
                    raise
                pool.free_all_blocks()
        # The reserved block stays allocated for the whole sort and the sort's allocations are carved from it: a thread allocating from the same pool outside this
        # module's lock can no longer take the room between the reservation and thrust's temporaries (releasing the block at once left that window open).
        backed = _ReserveBacked(cp, pool, hold)
        try:
            with cp.cuda.using_allocator(backed.malloc):
                yield backed
        finally:
            backed.release()
            del hold


def ensure_sort_headroom(a: Any, need: "Optional[int]" = None) -> None:
    """Raise cupy's ``OutOfMemoryError`` when a sort of ``a`` would not fit: the current pool's limit or the device itself (a sort that runs out of
    device memory inside thrust aborts the process just as one over the pool limit does), after releasing the pool's cached free blocks."""
    import cupy as cp

    pool = _current_pool(cp)
    need = _sort_need_bytes(a) if need is None else int(need)
    if _room(cp, pool) >= need:
        return
    if pool is not None:
        pool.free_all_blocks()
    room = _room(cp, pool)
    if room < need:
        raise cp.cuda.memory.OutOfMemoryError(need, room, int(pool.get_limit()) if pool is not None else 0)


#: Vector length from which a 2-D sort runs as one 1-D sort per column or row. cupy sorts a 2-D array in one batched call that is 3.5 to 5 times slower than the 1-D sorts of the same vectors
#: at 300000 rows (32 columns: 103 ms against 19 ms, 1.6 times at 100000 rows) and faster than them below ~50000 rows, where a launch per column costs more than it saves; results are identical,
#: ties included.
_PER_VECTOR_SORT_MIN_LEN = 80_000
#: Longest vector the packed single-sort route takes: at 300000 rows it is level with the per-vector sorts (21.3 ms against 23.0 for 32 columns) and costs 24 bytes per element, so the loop keeps it.
_PACKED_MAX_LEN = 200_000


def _vectors_of(a: Any, axis: int) -> "tuple[int, int] | None":
    """``(vector length, vector count)`` of a 2-D ``a`` sorted along ``axis``, or ``None`` when the sort is not a long-vector 2-D one."""
    if getattr(a, "ndim", 0) != 2:
        return None
    ax = axis % 2
    length, count = int(a.shape[ax]), int(a.shape[1 - ax])
    return (length, count) if length >= _PER_VECTOR_SORT_MIN_LEN and count > 1 else None


def _sorted_per_vector(cp: Any, a: Any, axis: int, argsort: bool) -> Any:
    """``cupy.argsort`` / ``cupy.sort`` of 2-D ``a`` along ``axis`` as one 1-D sort per vector, written into one output."""
    ax = axis % 2
    out = cp.empty(a.shape, dtype=cp.int64 if argsort else a.dtype)
    fn = cp.argsort if argsort else cp.sort
    for j in range(int(a.shape[1 - ax])):
        if ax == 0:
            out[:, j] = fn(a[:, j])
        else:
            out[j] = fn(a[j])
    return out


def _torch_chosen(a: Any, axis: int) -> bool:
    """Whether the kernel-tuning cache chooses ``torch.sort`` for a sort of ``a`` along ``axis`` (see :func:`_torch_route`)."""
    if getattr(a, "ndim", 0) not in (1, 2) or not getattr(a, "size", 0):
        return False
    length = int(a.shape[axis % a.ndim])
    from ._sort_backend_ktc import use_torch_sort

    return bool(use_torch_sort(length, int(a.size) // max(1, length)))


def _torch_route(cp: Any, a: Any, axis: int, argsort: bool) -> Any:
    """The result of ``torch.sort`` (see ``_torch_sort``) when the kernel-tuning cache chooses it for this shape, else ``None`` (cupy sorts)."""
    if not _torch_chosen(a, axis):
        return None
    from ._torch_sort import torch_sorted

    return torch_sorted(cp, a, axis, argsort)


def _packed_route(cp: Any, a: Any, axis: int) -> Any:
    """The order of the rows of the C-contiguous float32 matrix ``a`` from one packed radix sort (``packed_f32_argsort``) when ``a`` is sorted along its last axis, the sort is not longer than ``_PACKED_MAX_LEN`` (above it
    the per-vector sorts win) and the card holds the keys, the sort's buffers and the order (32 bytes per element, plus the margin); ``None`` otherwise (the per-vector sorts run). ``MLFRAME_PACKED_SORT_ROUTE=0`` turns the route off (an A/B override).
    """
    if getattr(a, "ndim", 0) != 2 or a.dtype != cp.float32 or axis % 2 != 1 or not a.flags.c_contiguous or int(a.shape[1]) > _PACKED_MAX_LEN:
        return None
    from ._packed_sort_ktc import use_packed_sort

    if not use_packed_sort(int(a.shape[1]), int(a.shape[0])):  # the swept per-host verdict over (length, vectors); the fixed rule before the first sweep
        return None
    # 32 bytes an element: the 8-byte keys, the radix sort's alternate key buffer and its scratch (a key width), and the int64 order the unpack writes
    if with_margin(32 * int(a.size)) > device_room(cp):
        return None
    return packed_f32_argsort(cp, a)


def device_argsort(a: Any, axis: int = -1, **kwargs: Any) -> Any:
    """``cupy.argsort(a, axis, **kwargs)`` that raises ``OutOfMemoryError`` instead of aborting when the pool is short."""
    import cupy as cp

    if not kwargs:
        packed = _packed_route(cp, a, axis)  # outside ``sort_room``: the packed sort takes the pool's lock itself, and the lock is not reentrant
        if packed is None:
            packed = _f64_two_pass_route(cp, a, axis)  # likewise outside: each of its radix passes holds its own room
        if packed is not None:
            return packed
    with sort_room(a) as room:
        out = _torch_route(cp, a, axis, True) if not kwargs else None
        if out is None:
            out = _sorted_per_vector(cp, a, axis, True) if not kwargs and _vectors_of(a, axis) is not None else cp.argsort(a, axis=axis, **kwargs)
    out = detached(room, out)
    del room
    _sweep_live_rooms()
    return out


def device_sort(a: Any, axis: int = -1, in_place: bool = False, **kwargs: Any) -> Any:
    """``cupy.sort(a, axis, **kwargs)`` that raises ``OutOfMemoryError`` instead of aborting when the pool is short.

    ``in_place``: the caller does not read ``a`` again, so the library route sorts it in place and returns it (``cupy.sort`` is a copy and the same in-place sort: the copy is the only difference,
    0.37 ms of the 8.8 ms of a 151 x 15000 packed-key KSG block). The packed and two-pass routes return a new array either way."""
    import cupy as cp

    if not kwargs:
        order = _packed_route(cp, a, axis)  # the values are the packed order's gather: 2.1 to 2.4 times faster than the library's 2-D value sort (64 x 50000: 9.7 ms against 23.6)
        if order is None:
            order = _f64_two_pass_route(cp, a, axis)
        if order is not None:
            return cp.take_along_axis(a, order, axis=1)
    torch = not kwargs and _torch_chosen(a, axis)
    # the library's 1-D value sort holds its own size (and the copy unless in place), not an argsort's indices and segment keys
    need = value_sort_need_bytes(a, in_place) if getattr(a, "ndim", 0) == 1 and not torch else None
    with sort_room(a, need) as room:
        out = _torch_route(cp, a, axis, False) if torch else None
        if out is None:
            if not kwargs and _vectors_of(a, axis) is not None:
                out = _sorted_per_vector(cp, a, axis, False)
            elif in_place and not kwargs:
                a.sort(axis=axis)
                out = a
            else:
                out = cp.sort(a, axis=axis, **kwargs)
    out = detached(room, out)
    del room
    _sweep_live_rooms()
    return out


def _guarded(name: str) -> Any:
    """``cupy.<name>`` behind :func:`ensure_sort_headroom` on its first argument (the routine sorts it through thrust)."""

    def call(a: Any, *args: Any, **kwargs: Any) -> Any:
        """``cupy.<name>(a, *args, **kwargs)`` that raises ``OutOfMemoryError`` instead of aborting when the pool is short."""
        import cupy as cp

        if not hasattr(a, "nbytes"):
            return getattr(cp, name)(a, *args, **kwargs)
        with sort_room(a) as room:
            out = getattr(cp, name)(a, *args, **kwargs)
        if hasattr(out, "data"):
            out = detached(room, out)
        del room
        _sweep_live_rooms()
        return out

    call.__name__ = f"device_{name}"
    return call


#: Sorting routines of cupy beyond sort / argsort (unique, median, percentile and quantile sort their input through thrust).
device_unique = _guarded("unique")
device_median = _guarded("median")
device_percentile = _guarded("percentile")
device_quantile = _guarded("quantile")

__all__ = ["release_cached_blocks", "releases_cached_blocks", "detached", "device_argsort", "device_median", "device_percentile", "device_quantile", "device_sort", "device_unique", "ensure_sort_headroom", "sort_room"]


_PACK_KERNELS: "dict[Any, tuple]" = {}
_KERNEL_BUILD_LOCK = threading.Lock()  # one compile per process for the f64 kernel cache
_PACK_KERNELS_LOCK = threading.Lock()


def _pack_kernels(cp: Any) -> tuple:
    """The two elementwise kernels of :func:`packed_f32_argsort`, compiled once per process: one that writes the packed 64-bit key of every element in a single coalesced pass (four bytes read and eight written
    per element, where the unfused cupy expression made eleven passes and as many temporaries) and one that reads the row id back from a sorted key."""
    with _PACK_KERNELS_LOCK:
        got = _PACK_KERNELS.get(cp)
        if got is None:
            got = _PACK_KERNELS[cp] = _build_pack_kernels(cp)
    return got


def _build_pack_kernels(cp: Any) -> tuple:
    """Compile the pack and unpack kernels of :func:`_pack_kernels` (called once per cupy module under its lock)."""
    pack = cp.ElementwiseKernel(
        "float32 x, int64 rows, int32 row_bits",
        "uint64 out",
        """
        unsigned int b = isnan(x) ? 0x7FC00000u : __float_as_uint(x + 0.0f);  // + 0.0 turns -0.0 into 0.0: equal values tie by row, as a numeric sort does; every NaN is one key above +inf (last, as in a numeric sort)
        unsigned long long key = (unsigned long long)(b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u));
        long long col = i / rows;
        out = ((unsigned long long)col << (32 + row_bits)) | (key << row_bits) | (unsigned long long)(i - col * rows);
        """,
        "mlframe_pack_f32_key",
    )
    unpack = cp.ElementwiseKernel("uint64 p, uint64 mask", "int64 o", "o = (long long)(p & mask)", "mlframe_unpack_row_id")
    return (pack, unpack)


def packed_f32_argsort(cp: Any, xd: Any) -> Any:
    """``(width, rows)`` int64 stable ascending row order of every row of the finite float32 matrix ``xd``, from ONE radix sort of 64-bit keys ``column | order-preserving value bits | row id``: the columns stay in
    contiguous segments and the low bits of the sorted keys are the row ids (ties in row order, as a stable sort; ``-0.0`` is read as ``0.0``). The keys are built and unpacked by one fused kernel each, so the sort
    is the only multi-pass step (``packed_f32_argsort_v1`` is the unfused cupy expression this replaced: 12.1 ms against 7 ms for 32 columns at 100000 rows). ``None`` when the three fields do not fit 64 bits (rows
    beyond 2^22 with 1000 columns): the caller sorts per column. NaN sorts last."""
    got = packed_f32_sorted_keys(cp, xd)
    if got is None:
        return None
    packed, row_bits = got
    _, unpack = _pack_kernels(cp)
    return unpack(packed, cp.uint64((1 << row_bits) - 1)).reshape(int(xd.shape[0]), int(xd.shape[1]))


def packed_f32_sorted_keys(cp: Any, xd: Any) -> "tuple[Any, int] | None":
    """``(keys, row_bits)``: the sorted flat uint64 keys ``column | order-preserving value bits | row id`` of :func:`packed_f32_argsort` (row id in the low ``row_bits`` bits; column ``c`` holds positions
    ``c * rows`` to ``(c + 1) * rows``), for a kernel that reads the sorted values and the row order from the keys themselves; ``None`` when the three fields do not fit 64 bits."""
    width, rows = int(xd.shape[0]), int(xd.shape[1])
    row_bits = max(1, (rows - 1).bit_length())
    col_bits = max(1, (width - 1).bit_length())
    if 32 + row_bits + col_bits > 64:
        return None
    pack, _ = _pack_kernels(cp)
    src = xd if xd.flags.c_contiguous and xd.dtype == cp.float32 else cp.ascontiguousarray(xd, dtype=cp.float32)
    packed = pack(src.reshape(-1), cp.int64(rows), cp.int32(row_bits))
    return device_sort(packed, in_place=True), row_bits  # a short pool raises OutOfMemoryError in the sort, where thrust would abort the process


_PACK_FLAG: "dict[Any, Any]" = {}


def _pack_flag_kernel(cp: Any) -> Any:
    """``mlframe_pack_f32_key`` that also sets ``bad[0]`` to 1 when a value is not finite (the caller zeroes it; every writer stores the same 1), compiled once per cupy module."""
    with _PACK_KERNELS_LOCK:
        got = _PACK_FLAG.get(cp)
        if got is None:
            got = _PACK_FLAG[cp] = cp.ElementwiseKernel(
                "float32 x, int64 rows, int32 row_bits",
                "uint64 out, raw int32 bad",
                """
                if (!isfinite(x)) bad[0] = 1;
                unsigned int b = isnan(x) ? 0x7FC00000u : __float_as_uint(x + 0.0f);
                unsigned long long key = (unsigned long long)(b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u));
                long long col = i / rows;
                out = ((unsigned long long)col << (32 + row_bits)) | (key << row_bits) | (unsigned long long)(i - col * rows);
                """,
                "mlframe_pack_f32_key_flag",
            )
    return got


def packed_f32_sorted_keys_finite(cp: Any, xd: Any) -> "tuple[Any, int] | None":
    """:func:`packed_f32_sorted_keys` of a float32 matrix that is entirely finite; ``None`` when a value is not finite, the matrix is not float32 or the key fields do not fit 64 bits. The
    finiteness test rides the packing pass and its flag is read before the sort (the ``isfinite`` and ``all`` launches of a separate test are not made)."""
    if xd.dtype != cp.float32:
        return None
    width, rows = int(xd.shape[0]), int(xd.shape[1])
    row_bits = max(1, (rows - 1).bit_length())
    col_bits = max(1, (width - 1).bit_length())
    if 32 + row_bits + col_bits > 64:
        return None
    bad = cp.zeros(1, dtype=cp.int32)
    packed = cp.empty(width * rows, dtype=cp.uint64)
    _pack_flag_kernel(cp)(cp.ascontiguousarray(xd).reshape(-1), cp.int64(rows), cp.int32(row_bits), packed, bad)
    if int(bad.get()[0]):
        return None
    return device_sort(packed, in_place=True), row_bits


def packed_f32_argsort_v1(cp: Any, xd: Any) -> Any:
    """``(width, rows)`` int64 stable ascending row order of every row of the finite float32 matrix ``xd``, from ONE radix sort of 64-bit keys ``column | order-preserving value bits | row id``: the columns stay in
    contiguous segments and the low bits of the sorted keys are the row ids (ties in row order, as a stable sort; ``-0.0`` is read as ``0.0``). Three times the speed of a ``cp.argsort`` per column at 100000
    rows (15 ms against 53 ms for 80 columns). ``None`` when the three fields do not fit 64 bits (rows beyond 2^22 with 1000 columns): the caller sorts per column. The caller guarantees finite values.
    """
    width, rows = int(xd.shape[0]), int(xd.shape[1])
    row_bits = max(1, (rows - 1).bit_length())
    col_bits = max(1, (width - 1).bit_length())
    if 32 + row_bits + col_bits > 64:
        return None
    bits = (xd + cp.float32(0.0)).view(cp.uint32)  # + 0.0 turns -0.0 into 0.0: equal values tie by row, as a numeric sort does
    flip = cp.where((bits >> 31) != 0, cp.uint32(0xFFFFFFFF), cp.uint32(0x80000000))
    key = (bits ^ flip).astype(cp.uint64)
    cols = (cp.arange(width, dtype=cp.uint64) << cp.uint64(32 + row_bits))[:, None]
    packed = (cols | (key << cp.uint64(row_bits)) | cp.arange(rows, dtype=cp.uint64)[None, :]).ravel()
    packed = device_sort(packed, in_place=True)  # a short pool raises OutOfMemoryError here, where thrust would abort the process
    return (packed & cp.uint64((1 << row_bits) - 1)).astype(cp.int64).reshape(width, rows)


#: Smallest float64 matrix (elements) the two-pass radix row sort takes; below it the library sort is faster (50 x 2000: 1.31 ms against 2.02, 100 x 5000: 4.9 against 3.6).
_F64_TWO_PASS_MIN_SIZE = 400_000
_F64_KERNELS: "dict[Any, tuple]" = {}


def _f64_kernels(cp: Any) -> tuple:
    """The key, segment and row-id kernels of :func:`two_pass_f64_argsort`, compiled once per process."""
    with _KERNEL_BUILD_LOCK:
        got = _F64_KERNELS.get(cp)
        if got is None:
            key = cp.ElementwiseKernel(
                # Intentional float64: the key type of the two-pass sort of 64-bit floats
                "float64 x",
                "uint64 k",
                """
                // -0.0 reads as 0.0 and every NaN is one key above +inf: equal values keep their row order in the stable sort, as cupy's comparison sort orders them
                unsigned long long b = isnan(x) ? 0xFFFFFFFFFFFFFFFFULL : (x == 0.0 ? 0x8000000000000000ULL : (unsigned long long)__double_as_longlong(x));
                k = isnan(x) ? b : (x == 0.0 ? b : ((b >> 63) ? ~b : (b | 0x8000000000000000ULL)));
                """,
                "mlframe_f64_order_key",
            )
            seg16 = cp.ElementwiseKernel("int64 p, int64 rows", "uint16 s", "s = (unsigned short)(p / rows)", "mlframe_f64_segment_u16")
            seg32 = cp.ElementwiseKernel("int64 p, int64 rows", "int32 s", "s = (int)(p / rows)", "mlframe_f64_segment_i32")
            row = cp.ElementwiseKernel("raw int64 p, int64 q, int64 rows", "int64 r", "long long v = p[q]; r = v - (v / rows) * rows", "mlframe_f64_row_id")
            got = _F64_KERNELS[cp] = (key, seg16, seg32, row)
        return got


def two_pass_f64_argsort(cp: Any, xd: Any) -> Any:
    """``(width, rows)`` int64 stable ascending order of every row of the double matrix ``xd``, equal to ``cupy.argsort(xd, axis=1)`` (ties, ``-0.0``, NaN last included), from two radix sorts.

    64 bits of value leave none for the column, so the packed single sort of :func:`packed_f32_argsort` cannot hold a double. Two stable least-significant-first passes do: all elements by their
    order-preserving value key, then that order stably by its column. cupy sorts a double through a comparison merge sort (the double keys of the KSG redo blocks were its largest double sort in a
    100000 x 1000 fit); the radix passes run 1.4 to 1.8 times faster from half a million elements (300 x 100000: 184 ms against 329 ms, identical orders)."""
    width, rows = int(xd.shape[0]), int(xd.shape[1])
    key, seg16, seg32, row = _f64_kernels(cp)
    keys = key(xd if xd.flags.c_contiguous else cp.ascontiguousarray(xd)).reshape(-1)
    with sort_room(keys) as room:
        p = cp.argsort(keys)
    p = detached(room, p)  # the second pass reserves its own room: the first pass's block is given back before it
    del keys
    seg = (seg16 if width < 65536 else seg32)(p, cp.int64(rows))
    with sort_room(seg) as room:
        q = cp.argsort(seg)
    q = detached(room, q)
    del room
    _sweep_live_rooms()
    del seg
    return row(p, q, cp.int64(rows)).reshape(width, rows)


def _f64_two_pass_route(cp: Any, a: Any, axis: int) -> Any:
    """:func:`two_pass_f64_argsort` for a 2-D double sort along the last axis of at least ``_F64_TWO_PASS_MIN_SIZE`` elements, else ``None``. ``MLFRAME_F64_TWO_PASS_SORT=0`` turns the route off (an A/B override)."""
    if (
        # Intentional float64: the key type of the two-pass sort of 64-bit floats
        getattr(a, "ndim", 0) != 2 or a.dtype != cp.float64 or axis % 2 != 1 or int(a.size) < _F64_TWO_PASS_MIN_SIZE
    ):  # Intentional float64: the route is the double one
        return None
    if os.environ.get("MLFRAME_F64_TWO_PASS_SORT", "1").strip().lower() in ("0", "false", "off", "no"):
        return None
    return two_pass_f64_argsort(cp, a)
