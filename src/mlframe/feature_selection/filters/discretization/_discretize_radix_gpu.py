"""Device quantile discretiser by column blocks and ONE radix sort per block: the twin of ``_discretize_2d_array_njit`` for finite float32 frames.

``discretize_2d_array_cuda`` (``cp.percentile`` over the whole frame) asks for about eight times the frame as scratch and runs out of memory on a 4 GB card at 60 million cells, after which the host
kernel does the work (2.9 s for 200000 x 300; 45 s for 500000 x 1000 in a fit). Here a block of columns is uploaded as float32, every value becomes the 64-bit key ``column | order-preserving value
bits | row id``, one ``cp.sort`` of the block's keys orders every column, and only the ``n_bins + 1`` order statistics each column needs for its edges are read (the edges themselves are made on the
host with numba's own ``np.percentile`` arithmetic, so they are the host kernel's edges to the last bit). The code of a value is the number of inner edges not above it (``searchsorted(side="right")``),
counted by comparisons on the device. The codes equal the host kernel's for finite float32 input; a block with a non-finite value, a non-float32 dtype or a frame that does not fit returns ``None`` and the
caller keeps the other paths. Host or device is chosen by the kernel-tuning entry of ``discretize_2d_array``.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from .._device_budget import fit_items, with_margin

from .._device_sort_safe import releases_cached_blocks
from .._fast_host_ops import take_columns

logger = logging.getLogger(__name__)

__all__ = ["discretize_quantile_radix_device"]

#: device bytes per row and column of a block: the float32 values, the 64-bit keys and their sorted copy, the gathered values, the codes and a comparison temporary.
_BYTES_PER_CELL = 64
#: share of the free device memory one block may take.


def _percentile_ranks(n: int, n_bins: int) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """``(lower index, upper index, fraction)`` of numba's ``np.percentile`` for ``n`` values at the quantiles ``linspace(0, 100, n_bins + 1)``: ``rank = 1 + (n - 1) * q / 100``,
    ``f = floor(rank)``, ``m = rank - f``, the order statistics ``f - 1`` and ``f`` (the latter clipped to the last value)."""
    q = np.linspace(0.0, 100.0, n_bins + 1)
    rank = 1 + (n - 1) * np.true_divide(q, 100.0)
    f = np.floor(rank)
    m = rank - f
    lo = (f - 1).astype(np.int64)
    hi = np.minimum(lo + 1, n - 1)
    return lo, hi, m


@releases_cached_blocks
def discretize_quantile_radix_device(arr: np.ndarray, n_bins: int, dtype: type) -> Optional[np.ndarray]:
    """The ``(n, k)`` codes of the finite float32 matrix ``arr`` binned per column into ``n_bins`` quantile bins, as the host kernel gives them, or ``None`` when the device cannot take it."""
    try:
        import cupy as cp

        if arr.ndim != 2 or arr.dtype != np.float32 or int(arr.shape[0]) < 2 or int(n_bins) < 2:
            return None
        n, k = int(arr.shape[0]), int(arr.shape[1])
        row_bits = max(1, (n - 1).bit_length())
        from .._device_sort_safe import device_room, device_sort

        free = device_room(cp)  # the room under THIS stage's pool limit (concurrent stages share the card; a device-wide free count over-asks and WDDM then pages the device into host commit)
        col_block = fit_items(free, n * _BYTES_PER_CELL, k, slack=3.4)
        if 32 + row_bits + max(1, (col_block - 1).bit_length()) > 64:
            col_block = max(1, 1 << (64 - 32 - row_bits))
        lo, hi, m = _percentile_ranks(n, int(n_bins))
        out: np.ndarray = np.empty((n, k), dtype=dtype)
        # the frame goes up once when it fits the block share (a contiguous copy, 60 ms for 240 MB) and each block is cut and transposed on the device; else a block is uploaded as its own row-major slice.
        # (The host-side transpose of every block was the largest cost of the first version: 0.9 s of 1.6 s at 200000 x 300.)
        # a column-major input (``arr.T`` C-contiguous: a frame's columns stacked as rows) is read as rows: no transpose anywhere
        rows_in = arr.T if (arr.flags.f_contiguous and not arr.flags.c_contiguous) else None
        whole = cp.asarray(np.ascontiguousarray(arr)) if (rows_in is None and with_margin(arr.nbytes) <= free) else None
        for j0 in range(0, k, col_block):
            j1 = min(k, j0 + col_block)
            if rows_in is not None:
                xd = cp.asarray(rows_in[j0:j1])  # (b, n) float32, one contiguous row per column
            else:
                xd = cp.ascontiguousarray((whole[:, j0:j1] if whole is not None else cp.asarray(take_columns(arr, slice(j0, j1)))).T)  # (b, n) float32, one column per row
            if not bool(cp.isfinite(xd).all()):
                return None
            b = j1 - j0
            bits = (xd + cp.float32(0.0)).view(cp.uint32)  # + 0.0 reads -0.0 as 0.0, as the comparisons below do
            flip = cp.where((bits >> 31) != 0, cp.uint32(0xFFFFFFFF), cp.uint32(0x80000000))
            key = (bits ^ flip).astype(cp.uint64)
            cols = (cp.arange(b, dtype=cp.uint64) << cp.uint64(32 + row_bits))[:, None]
            packed = device_sort((cols | (key << cp.uint64(row_bits)) | cp.arange(n, dtype=cp.uint64)[None, :]).ravel()).reshape(b, n)
            del key, cols
            rows_lo = (packed[:, cp.asarray(lo)] & cp.uint64((1 << row_bits) - 1)).astype(cp.int64)
            rows_hi = (packed[:, cp.asarray(hi)] & cp.uint64((1 << row_bits) - 1)).astype(cp.int64)
            del packed
            lower = cp.take_along_axis(xd, rows_lo, axis=1).get().astype(np.float64)  # Intentional float64: numba's percentile arithmetic is double
            upper = cp.take_along_axis(xd, rows_hi, axis=1).get().astype(np.float64)  # Intentional float64: numba's percentile arithmetic is double
            edges = lower * (1 - m)[None, :] + upper * m[None, :]  # (b, n_bins + 1), the host kernel's expression
            inner = cp.asarray(np.ascontiguousarray(edges[:, 1:-1]))
            codes = cp.zeros((b, n), dtype=cp.int32)
            for e in range(inner.shape[1]):
                codes += xd >= inner[:, e : e + 1]
            out[:, j0:j1] = cp.ascontiguousarray(codes.T).astype(cp.dtype(dtype)).get()
        return out
    except Exception as exc:  # no device / out of memory: the other paths answer
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "discretize_radix_gpu_unavailable", logging.WARNING, "radix device discretiser unavailable (%s: %s); the other backends run", type(exc).__name__, exc)
        return None
