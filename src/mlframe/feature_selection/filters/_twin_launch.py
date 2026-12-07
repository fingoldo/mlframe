"""Block size of a twin kernel launch, taken from the device: occupancy over the kernel's registers and shared memory (pyutilz), capped by the work.

A launch that writes a literal block size ignores the card it runs on; this helper is the one place a twin asks the device.
"""

from __future__ import annotations

from typing import Any


def threads_for(kernel: Any, work_items: int) -> int:
    """Threads per block for ``kernel`` over ``work_items`` independent items, from the device's occupancy limits."""
    from pyutilz.performance.gpu_hw_launch import block_size_for

    return int(block_size_for(kernel, work_items=max(1, int(work_items))))


__all__ = ["threads_for"]


def pow2_floor(threads: int) -> int:
    """The largest power of two not above ``threads`` (tree reductions, bitonic networks and tree argmax need one)."""
    b = 1
    while b * 2 <= max(1, int(threads)):
        b *= 2
    return b


def block_for(kernel: Any, work: int) -> int:
    """Block size for a launch over ``work`` items: the occupancy size from ``threads_for``, clamped to 32..1024 and rounded down to a power of two."""
    t = max(32, int(threads_for(kernel, max(1, int(work)))))
    return min(1024, 1 << t.bit_length() - 1)
