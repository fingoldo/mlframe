"""Device sorts that cannot abort the process when the memory pool is short.

cupy sorts through thrust. A thrust temporary allocation that does not fit a memory pool with a hard limit (the default pool under
``ensure_fe_gpu_pool_limit``, a stage slot pool under FE stage concurrency) raises a C++ ``bad_alloc`` inside the allocator callback, and the
process terminates (``Fatal Python error: Aborted``) instead of the ``OutOfMemoryError`` every GPU path catches to take its host twin. Here the
pool behind the current allocator is checked first (its limit and the device's free memory), then the sort's room is reserved through the pool
under the pool's lock (``sort_room``): a short pool or device raises a cupy ``OutOfMemoryError`` in Python, before thrust runs.

KNOWN GAP (GPU11-15, audits/2026-11-09/_TRACKER.md, found 2026-11-11): ``sort_room``'s lock (``_pool_lock``) is a lock THIS MODULE owns, not
cupy's own pool-internal lock. It serializes `sort_room`/`device_argsort`/`device_sort` CALLS against EACH OTHER on the same pool, but any OTHER
code that allocates directly against the SAME pool object (``cp.empty(...)`` under the same ``using_allocator``, bypassing this module entirely)
is invisible to it and can still race the reserve-then-sort window, reproducing the exact ``Fatal Python error: Aborted`` this module exists to
prevent (reproduced in a single-threaded-equivalent test harness; see the tracker entry for the measured mechanism). Fixing this for real means
either threading every cupy allocation site in the project through the same lock (a large, cross-cutting change) or accepting and documenting
that concurrent allocation on a SHARED pool outside this module is unsupported - a design decision for whoever picks this up, not attempted here.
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


def _current_pool(cp: Any) -> Optional[Any]:
    """The memory pool behind the current thread's allocator (a stage slot pool or the default pool), or ``None`` when it is not a cupy pool."""
    alloc = cp.cuda.get_allocator()
    pool = getattr(alloc, "__self__", None)
    return pool if isinstance(pool, cp.cuda.MemoryPool) else None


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


def _trace_sort(cp: Any, a: Any, pool: Any) -> None:
    """Append one line per device sort to the file named by ``MLFRAME_SORT_ROOM_TRACE`` (shape, dtype, estimated need, device and pool room, allocator type, thread): a process that
    aborts inside thrust leaves the sort that killed it as the last line. Off (one dict lookup) when the variable is unset."""
    path = os.environ.get("MLFRAME_SORT_ROOM_TRACE", "").strip()
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(
                f"{time.time():.3f} thread={threading.get_ident()} shape={tuple(a.shape)} dtype={a.dtype} need={_sort_need_bytes(a)} room={_room(cp, pool)} "
                f"pool={'none' if pool is None else (int(pool.used_bytes()), int(pool.total_bytes()), int(pool.get_limit()))} allocator={type(cp.cuda.get_allocator()).__name__}\n"
            )
    except OSError as exc:
        log_throttle(logger, "_device_sort_safe.trace", logging.WARNING, "sort trace file %s not writable: %s", path, exc)


@contextlib.contextmanager
def sort_room(a: Any) -> "Iterator[None]":
    """Hold room for a sort of ``a`` in the current pool for the duration of the block, or raise cupy's ``OutOfMemoryError``.

    A free-memory check alone races: under FE stage concurrency another thread allocated between the check and thrust's own allocation, and
    thrust aborted the process (warm 100k fits, three cascades). Here the need is allocated through the pool (a short pool raises the ordinary
    ``OutOfMemoryError`` there) and released at once, so the block stays cached in the pool for thrust's temporaries; the pool's lock keeps the
    other threads of the same pool from taking it before the sort ran."""
    import cupy as cp

    ensure_sort_headroom(a)
    pool = _current_pool(cp)
    _trace_sort(cp, a, pool)
    if pool is None:
        yield
        return
    need = _sort_need_bytes(a)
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
        del hold
        yield


def ensure_sort_headroom(a: Any) -> None:
    """Raise cupy's ``OutOfMemoryError`` when a sort of ``a`` would not fit: the current pool's limit or the device itself (a sort that runs out of
    device memory inside thrust aborts the process just as one over the pool limit does), after releasing the pool's cached free blocks."""
    import cupy as cp

    pool = _current_pool(cp)
    need = _sort_need_bytes(a)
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


def _torch_route(cp: Any, a: Any, axis: int, argsort: bool) -> Any:
    """The result of ``torch.sort`` (see ``_torch_sort``) when the kernel-tuning cache chooses it for this shape, else ``None`` (cupy sorts)."""
    if getattr(a, "ndim", 0) not in (1, 2) or not getattr(a, "size", 0):
        return None
    length = int(a.shape[axis % a.ndim])
    from ._sort_backend_ktc import use_torch_sort

    if not use_torch_sort(length, int(a.size) // max(1, length)):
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
    with sort_room(a):
        if not kwargs:
            routed = _torch_route(cp, a, axis, True)
            if routed is not None:
                return routed
        if not kwargs and _vectors_of(a, axis) is not None:
            return _sorted_per_vector(cp, a, axis, True)
        return cp.argsort(a, axis=axis, **kwargs)


def device_sort(a: Any, axis: int = -1, **kwargs: Any) -> Any:
    """``cupy.sort(a, axis, **kwargs)`` that raises ``OutOfMemoryError`` instead of aborting when the pool is short."""
    import cupy as cp

    if not kwargs:
        order = _packed_route(cp, a, axis)  # the values are the packed order's gather: 2.1 to 2.4 times faster than the library's 2-D value sort (64 x 50000: 9.7 ms against 23.6)
        if order is None:
            order = _f64_two_pass_route(cp, a, axis)
        if order is not None:
            return cp.take_along_axis(a, order, axis=1)
    with sort_room(a):
        if not kwargs:
            routed = _torch_route(cp, a, axis, False)
            if routed is not None:
                return routed
        if not kwargs and _vectors_of(a, axis) is not None:
            return _sorted_per_vector(cp, a, axis, False)
        return cp.sort(a, axis=axis, **kwargs)


def _guarded(name: str) -> Any:
    """``cupy.<name>`` behind :func:`ensure_sort_headroom` on its first argument (the routine sorts it through thrust)."""

    def call(a: Any, *args: Any, **kwargs: Any) -> Any:
        """``cupy.<name>(a, *args, **kwargs)`` that raises ``OutOfMemoryError`` instead of aborting when the pool is short."""
        import cupy as cp

        if not hasattr(a, "nbytes"):
            return getattr(cp, name)(a, *args, **kwargs)
        with sort_room(a):
            return getattr(cp, name)(a, *args, **kwargs)

    call.__name__ = f"device_{name}"
    return call


#: Sorting routines of cupy beyond sort / argsort (unique, median, percentile and quantile sort their input through thrust).
device_unique = _guarded("unique")
device_median = _guarded("median")
device_percentile = _guarded("percentile")
device_quantile = _guarded("quantile")

__all__ = ["release_cached_blocks", "releases_cached_blocks", "device_argsort", "device_median", "device_percentile", "device_quantile", "device_sort", "device_unique", "ensure_sort_headroom", "sort_room"]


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
    width, rows = int(xd.shape[0]), int(xd.shape[1])
    row_bits = max(1, (rows - 1).bit_length())
    col_bits = max(1, (width - 1).bit_length())
    if 32 + row_bits + col_bits > 64:
        return None
    pack, unpack = _pack_kernels(cp)
    src = xd if xd.flags.c_contiguous and xd.dtype == cp.float32 else cp.ascontiguousarray(xd, dtype=cp.float32)
    packed = pack(src.reshape(-1), cp.int64(rows), cp.int32(row_bits))
    packed = device_sort(packed)  # a short pool raises OutOfMemoryError here, where thrust would abort the process
    return unpack(packed, cp.uint64((1 << row_bits) - 1)).reshape(width, rows)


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
    packed = device_sort(packed)  # a short pool raises OutOfMemoryError here, where thrust would abort the process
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
    with sort_room(keys):
        p = cp.argsort(keys)
    del keys
    seg = (seg16 if width < 65536 else seg32)(p, cp.int64(rows))
    with sort_room(seg):
        q = cp.argsort(seg)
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
