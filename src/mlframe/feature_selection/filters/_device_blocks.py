"""Streaming column blocks through a device stage, shrinking the block when the pool runs out of memory.

A stage that puts the whole ``(rows, columns)`` matrix and its per-basis, per-degree intermediates on the device needs a multiple of the matrix that grows with the column count; at a
thousand columns it exceeds the share of the card a concurrent stage owns. The columns are independent, so the stage runs on blocks of columns and the pieces are joined in order. The first
block is sized from the room under the calling thread's pool; a block that still runs out of memory is halved (the pool's cached blocks are released first) down to one column.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, List, Sequence, Tuple

import numpy as np


def first_block(cp: Any, n_rows: int, n_cols: int, itemsize: int, multiple: int) -> int:
    """Columns of the first block: ``multiple`` copies of a ``(rows, block)`` array in ``itemsize`` bytes, with their margin, fit the room under the calling thread's pool."""
    from ._device_budget import fit_items
    from ._device_sort_safe import device_room

    return fit_items(device_room(cp), int(n_rows) * int(itemsize) * int(multiple), int(n_cols), slack=5.0)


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


def item_blocks(cp: Any, n_items: int, bytes_per_item: int, cap_bytes: int = 256 << 20) -> List[Tuple[int, int]]:
    """Consecutive ``(lo, hi)`` blocks over ``n_items`` independent rows (or columns) of ``bytes_per_item`` device bytes each: a block holds at most ``cap_bytes`` and what fits, with its margin, the room
    under the calling thread's pool (``device_room``), and at least one item. The twins that take a whole ``(rows, columns)`` operand run their kernel once per block and join the pieces in order."""
    from ._device_budget import fit_bytes
    from ._device_sort_safe import device_room

    per = max(1, int(bytes_per_item))
    width = int(max(1, min(int(n_items), int(cap_bytes) // per, fit_bytes(device_room(cp)) // (5 * per))))
    return [(lo, min(int(n_items), lo + width)) for lo in range(0, int(n_items), width)]


def double_block_width_of(owner: str, name: str = "_BLOCK_BYTES") -> "Callable[[int], int]":
    """The column-block width function of a module that bounds a block of double precision rows by a byte constant: ``width(n_rows)`` is as many columns as the constant ``name`` of the module named
    ``owner`` (pass ``__name__``) holds at ``n_rows`` rows of double precision, at least one. The constant is read at call time, so a test or an operator replacing it takes effect."""

    def column_block_width(n_rows: int) -> int:
        """Columns per column block: as many as the owner's byte budget holds at ``n_rows`` rows of double precision (at least one)."""
        return int(max(1, getattr(sys.modules[owner], name) // max(1, 8 * int(n_rows))))

    return column_block_width


def upload_codes_widened(cp: Any, rows: Any, dtype: Any) -> Any:
    """The integer codes ``rows`` (a host array, or a sequence of equal-length host vectors that become its rows) as a resident ``dtype`` array.

    The codes cross the bus in the narrowest of ``uint8`` / ``uint16`` that holds every value and are widened on the device, so the kernel sees the ``dtype`` it reads while the transfer carries a fraction of the bytes.
    Equal values, the same device matrix: widening an integer is exact. Codes outside the unsigned range (a negative value, a value of 65536 or more) and a ``dtype`` that is not wider go up as ``dtype`` directly."""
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
