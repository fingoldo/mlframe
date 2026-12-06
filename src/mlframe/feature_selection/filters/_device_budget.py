"""Device-memory budgets from what an operation needs and what the card has free, never from a share of the card.

A share of the card's total memory is the wrong unit on both ends: a quarter of an 80 GB card is 20 GB kept free for a 100 MB operation, and a quarter of a 4 GB card is the whole of what the stages after it need. The
rules here start from the bytes the operation will hold (``need``), add a margin (:data:`MARGIN_FRACTION` of it plus :data:`MARGIN_FIXED_BYTES`) and compare with the memory that is free now:

* :func:`with_margin` is ``need`` plus its margin;
* :func:`spare_bytes` is the memory free above the VRAM cushion and the headroom the next dispatch asks for (a cache may grow by that much);
* :func:`cache_budget` is what a cache holding ``held`` bytes may hold: ``held`` plus the spare memory (it is below ``held`` when the card is short, which evicts the difference);
* :func:`max_items` is the number of items of ``per_item`` bytes (plus ``fixed`` bytes of scratch) a block may carry so that the block with its margin fits the room the calling thread's pool has now.
"""

from __future__ import annotations

from typing import Any

MARGIN_FRACTION = 0.10
MARGIN_FIXED_BYTES = 5 << 20


def with_margin(need: int) -> int:
    """``need`` bytes plus the margin (a tenth and 5 MB)."""
    return int(int(need) * (1.0 + MARGIN_FRACTION)) + MARGIN_FIXED_BYTES


def fit_bytes(room: int) -> int:
    """The largest ``need`` whose :func:`with_margin` fits ``room`` bytes (0 when ``room`` is below the fixed margin)."""
    return max(0, int((int(room) - MARGIN_FIXED_BYTES) / (1.0 + MARGIN_FRACTION)))


def fit_items(room: int, per_item: int, n_items: "int | None" = None, fixed: int = 0, slack: float = 1.0) -> int:
    """The number of items of ``per_item`` bytes a block can carry beside ``fixed`` bytes of scratch so that the block with its margin fits ``room`` bytes: at least 1, at most ``n_items`` when given (a block of one
    that does not fit fails on the device and the caller's out-of-memory path decides).

    ``slack`` multiplies ``per_item`` for the temporaries the per-item figure does not list (a sort's scratch, the expression temporaries of a packing, a sibling stage allocating in the same pool): a site whose
    figure was measured only as the arrays it keeps says so with the factor it needs, which is its own and not a share of the card."""
    items = (fit_bytes(room) - int(fixed)) // max(1, int(per_item * slack))
    return int(max(1, items if n_items is None else min(int(n_items), items)))


def room_bytes(cp: Any) -> int:
    """The bytes the calling thread's allocations can still get (the room under its pool's limit and the free device memory, idle cached blocks included)."""
    from ._device_sort_safe import device_room

    return int(device_room(cp))


def fits(cp: Any, need: int) -> bool:
    """Whether ``need`` bytes with their margin fit the room the calling thread has now."""
    return with_margin(need) <= room_bytes(cp)


def max_items(cp: Any, n_items: int, per_item: int, fixed: int = 0, slack: float = 1.0) -> int:
    """The number of items (1 to ``n_items``) of ``per_item`` bytes a block can carry beside ``fixed`` bytes of scratch so that the block with its margin fits the room now; at least 1 (a block of one that does not fit
    fails on the device and the caller's out-of-memory path decides)."""
    return fit_items(room_bytes(cp), per_item, n_items, fixed, slack)


def spare_bytes(cp: Any, nbytes: int = 0) -> int:
    """The memory free above the VRAM cushion and above the headroom the next dispatch is likely to ask for, less the margin of ``nbytes`` (may be negative: the card is short by that much)."""
    from ._fe_gpu_vram import _cushion_bytes, _own_pool_free_bytes, peak_request_bytes

    free, total = cp.cuda.runtime.memGetInfo()
    free_now = int(free) + _own_pool_free_bytes()  # the idle blocks of our own pools are free for the next allocation
    headroom = max(int(peak_request_bytes()), 2 * int(nbytes))
    return free_now - _cushion_bytes(int(total)) - headroom - (with_margin(nbytes) - int(nbytes))


def cache_budget(cp: Any, held: int, fallback: int = 1 << 30) -> int:
    """The bytes a device cache that holds ``held`` bytes may hold: ``held`` plus the spare memory. ``fallback`` when the device cannot be read."""
    try:
        return max(0, int(held) + spare_bytes(cp))
    except Exception:  # no device information: a fixed budget
        return int(fallback)


__all__ = ["MARGIN_FIXED_BYTES", "MARGIN_FRACTION", "cache_budget", "fit_bytes", "fit_items", "fits", "max_items", "room_bytes", "spare_bytes", "with_margin"]
