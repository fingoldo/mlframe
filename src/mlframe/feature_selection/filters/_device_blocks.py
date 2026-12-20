"""Streaming column blocks through a device stage, shrinking the block when the pool runs out of memory.

A stage that puts the whole ``(rows, columns)`` matrix and its per-basis, per-degree intermediates on the device needs a multiple of the matrix that grows with the column count; at a
thousand columns it exceeds the share of the card a concurrent stage owns. The columns are independent, so the stage runs on blocks of columns and the pieces are joined in order. The first
block is sized from the room under the calling thread's pool; a block that still runs out of memory is halved (the pool's cached blocks are released first) down to one column.
"""

from __future__ import annotations

import sys
import threading
from concurrent.futures import Future
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np


def first_block(cp: Any, n_rows: int, n_cols: int, itemsize: int, multiple: int) -> int:
    """Columns of the first block: ``multiple`` copies of a ``(rows, block)`` array in ``itemsize`` bytes, with their margin, fit the room under the calling thread's pool."""
    from ._device_budget import fit_items
    from ._device_sort_safe import device_room

    return fit_items(device_room(cp), int(n_rows) * int(itemsize) * int(multiple), int(n_cols), slack=2.0)


def run_column_blocks(cp: Any, n_cols: int, block: int, work: Callable[[int, int], Any]) -> List[Any]:
    """``[work(lo, hi), ...]`` over consecutive column blocks starting at ``block`` columns; a block that runs out of device memory is retried at half the width."""
    from ._device_sort_safe import _current_pool

    pieces: List[Any] = []
    lo = 0
    width = max(1, min(int(n_cols), int(block)))
    while lo < n_cols:
        hi = min(n_cols, lo + width)
        try:
            piece = work(lo, hi)
        except cp.cuda.memory.OutOfMemoryError:
            if width == 1:
                raise
            for pool in (_current_pool(cp), cp.get_default_memory_pool()):
                if pool is not None:
                    pool.free_all_blocks()
            width = max(1, width // 2)
            continue
        pieces.append(piece)
        lo = hi
    return pieces


def run_column_blocks_ahead(cp: Any, n_cols: int, block: int, load: Callable[[int, int], Any], work: Callable[[int, int, Any], Any]) -> List[Any]:
    """``[work(lo, hi, load(lo, hi)), ...]`` over consecutive column blocks, with the load (the host copy and upload) of block ``i + 1`` running on a second thread and stream while ``work`` runs block ``i``.

    The blocks are half the width :func:`run_column_blocks` would take, so the block being worked and the one being loaded hold together what one block held (no growth of the device share). ``load`` must not touch
    state ``work`` writes; ``work`` runs on the calling thread and stream, after the stream waits for the load's event. A block that runs out of device memory ends the overlap: the remaining columns run one block at
    a time through :func:`run_column_blocks`."""
    from concurrent.futures import ThreadPoolExecutor

    from ._device_sort_safe import _current_pool
    from ._edge_pool import _capture_device_scope

    width = max(1, min(int(n_cols), int(block) // 2))
    spans = [(lo, min(int(n_cols), lo + width)) for lo in range(0, int(n_cols), width)]

    def serial(first: int) -> List[Any]:
        """The columns from ``first`` on, one block at a time."""
        return run_column_blocks(cp, int(n_cols) - first, width, lambda a, b: work(first + a, first + b, load(first + a, first + b)))

    if len(spans) < 2:
        return serial(0)
    scope = _capture_device_scope()

    def stage(span: Tuple[int, int]) -> Tuple[Any, Any]:
        """The loaded block of ``span`` and the event that marks its upload complete, made on the second stream."""
        with scope():
            with cp.cuda.Stream(non_blocking=True) as stream:
                handle = load(span[0], span[1])
                event = stream.record()
            return handle, event

    pieces: List[Any] = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending: "Optional[Future[Tuple[Any, Any]]]" = pool.submit(stage, spans[0])
        i = 0
        while i < len(spans):
            span = spans[i]
            try:
                assert pending is not None  # the block being worked was submitted one trip earlier
                handle, event = pending.result()
                pending = pool.submit(stage, spans[i + 1]) if i + 1 < len(spans) else None
                cp.cuda.get_current_stream().wait_event(event)
                pieces.append(work(span[0], span[1], handle))
                i += 1
            except cp.cuda.memory.OutOfMemoryError:
                if pending is not None:
                    try:
                        pending.result()
                    except cp.cuda.memory.OutOfMemoryError:
                        pass
                handle = None
                for pool_ in (_current_pool(cp), cp.get_default_memory_pool()):
                    if pool_ is not None:
                        pool_.free_all_blocks()
                return pieces + serial(span[0])
    return pieces


def item_blocks(cp: Any, n_items: int, bytes_per_item: int, cap_bytes: int = 256 << 20) -> List[Tuple[int, int]]:
    """Consecutive ``(lo, hi)`` blocks over ``n_items`` independent rows (or columns) of ``bytes_per_item`` device bytes each: a block holds at most ``cap_bytes`` and what fits, with its margin, the room
    under the calling thread's pool (``device_room``), and at least one item. The twins that take a whole ``(rows, columns)`` operand run their kernel once per block and join the pieces in order.
    """
    from ._device_budget import fit_bytes
    from ._device_sort_safe import device_room

    per = max(1, int(bytes_per_item))
    width = int(max(1, min(int(n_items), int(cap_bytes) // per, fit_bytes(device_room(cp)) // (5 * per))))
    return [(lo, min(int(n_items), lo + width)) for lo in range(0, int(n_items), width)]


def double_block_width_of(owner: str, name: str = "_BLOCK_BYTES") -> "Callable[[int], int]":
    """The column-block width function of a module that bounds a block of double precision rows by a byte constant: ``width(n_rows)`` is as many columns as the constant ``name`` of the module named
    ``owner`` (pass ``__name__``) holds at ``n_rows`` rows of double precision, at least one. The constant is read at call time, so a test or an operator replacing it takes effect.
    """

    def column_block_width(n_rows: int) -> int:
        """Columns per column block: as many as the owner's byte budget holds at ``n_rows`` rows of double precision (at least one)."""
        return int(max(1, getattr(sys.modules[owner], name) // max(1, 8 * int(n_rows))))

    return column_block_width


def upload_codes_widened(cp: Any, rows: Any, dtype: Any) -> Any:
    """The integer codes ``rows`` (a host array, or a sequence of equal-length host vectors that become its rows) as a resident ``dtype`` array.

    The codes cross the bus in the narrowest of ``uint8`` / ``uint16`` that holds every value and are widened on the device, so the kernel sees the ``dtype`` it reads while the transfer carries a fraction of the bytes.
    Equal values, the same device matrix: widening an integer is exact. Codes outside the unsigned range (a negative value, a value of 65536 or more) and a ``dtype`` that is not wider go up as ``dtype`` directly.
    """
    arrays: "Sequence[np.ndarray]" = [rows] if isinstance(rows, np.ndarray) else [np.asarray(r) for r in rows]
    target = np.dtype(dtype)
    narrow = target
    if arrays and all(a.size for a in arrays):
        lo = min(int(a.min()) for a in arrays)
        hi = max(int(a.max()) for a in arrays)
        if lo >= 0:
            for cand in (np.dtype(np.uint8), np.dtype(np.uint16)):
                if hi <= np.iinfo(cand).max:
                    narrow = cand if cand.itemsize < target.itemsize else target
                    break
    host = np.ascontiguousarray(rows if isinstance(rows, np.ndarray) else np.stack(arrays), dtype=narrow)
    dev = cp.asarray(host)
    return dev if narrow == target else dev.astype(target)


GATHER_GROUP = 64  # equal-length columns stacked per launch (a (64, n) float32 stack is 25 MB at 100000 rows)


_GATHER_PTRS: dict = {}
_GATHER_PTRS_LOCK = threading.Lock()


def _gather_ptrs_kernel(cp: Any) -> Any:
    """``out[j, r] = columns[j][rows[r]]`` through a device table of the column addresses, in one launch for every column (consecutive threads take consecutive output rows of one column, so the
    writes coalesce); cupy specialises it per column type, the row indices are int64.

    Profiled (nvprof and interleaved warm timings, GTX 1050 Ti at 1746 MHz, 56 C, 40 float32 columns x 80000 sorted rows of 100000): 0.65 ms against 1.20 ms for the stack and the take;
    occupancy 0.92, SM efficiency 99.6 percent, load efficiency 83 percent, store efficiency 100 percent, no local memory."""
    key = int(cp.cuda.Device().id)
    with _GATHER_PTRS_LOCK:
        fn = _GATHER_PTRS.get(key)
        if fn is None:
            fn = _GATHER_PTRS[key] = cp.ElementwiseKernel(
                "raw uint64 table, raw int64 rows, int64 m",
                "T out",
                "const long long j = i / m, r = i - j * m; out = ((const T*)table[j])[rows[r]];",
                "mlframe_gather_rows_ptrs",
            )
    return fn


def gather_rows(cp: Any, columns: Sequence[Any], rows_d: Any, out: Any = None) -> Any:
    """The ``(k, len(rows_d))`` array whose row ``j`` is ``columns[j][rows_d]`` for equal-length device ``columns``: one gather through a table of the column addresses (contiguous columns of the
    output's dtype), else one stack and one take per group of :data:`GATHER_GROUP` columns instead of one take per column.
    ``out`` is an optional ``(k, len(rows_d))`` array of the columns' dtype to fill."""
    k = len(columns)
    if out is None:
        out = cp.empty((k, int(rows_d.shape[0])), dtype=columns[0].dtype)
    m = int(rows_d.shape[0])
    if k and m and rows_d.dtype == cp.int64 and out.flags.c_contiguous and all(c.dtype == out.dtype and c.ndim == 1 and c.flags.c_contiguous for c in columns):
        # the columns read in place through a table of their addresses: one launch and no stacked copy (a stack and a take per group of GATHER_GROUP columns before)
        table = cp.asarray(np.array([c.data.ptr for c in columns], dtype=np.uint64))
        _gather_ptrs_kernel(cp)(table, rows_d, np.int64(m), out)
        return out
    for j0 in range(0, k, GATHER_GROUP):
        part = columns[j0 : j0 + GATHER_GROUP]
        cp.take(cp.stack(list(part)), rows_d, axis=1, out=out[j0 : j0 + len(part)])
    return out
