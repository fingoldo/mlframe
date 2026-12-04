"""GPU twin of ``_oof_cell2d_fe._cells``: the 2-D cell index of every row from the two edge sets, ``ia * (len(eb) + 1) + ib``, with ``-1`` where either value
is not finite, and the cell count ``(len(ea) + 1) * (len(eb) + 1)``; one fused launch.

One thread per row: it counts the edges at or below each value by a binary search (the ``searchsorted(side="right")`` of the host), forms the cell,
and writes ``-1`` for a non-finite row. The comparison is on the staged values, so the kernel runs in double precision: a float32 rounding could move
a value across an edge that the host places differently. Returns None when no CUDA device is available, so the host path stays.

Type-generic source: ``{REAL}`` is the type of the values and the edges; it is double for the reason above.

Device memory: two columns and their edge vectors per call (a column block of width two) and the cell id column; the caller's row block bounds n.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
__device__ long long upper_bound_{REAL}(const {REAL}* __restrict__ e, const long long ne, const {REAL} v)
{
    long long lo = 0, hi = ne;
    while (lo < hi) {
        const long long mid = (lo + hi) >> 1;
        if (e[mid] <= v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

extern "C" __global__ void cells_{REAL}(const {REAL}* __restrict__ a, const {REAL}* __restrict__ b, const {REAL}* __restrict__ ea, const long long nea,
                                        const {REAL}* __restrict__ eb, const long long neb, long long* __restrict__ cell, const long long n)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const {REAL} av = a[r];
    const {REAL} bv = b[r];
    if (!isfinite(av) || !isfinite(bv)) {
        cell[r] = -1;
        return;
    }
    const long long ia = upper_bound_{REAL}(ea, nea, av);
    const long long ib = upper_bound_{REAL}(eb, neb, bv);
    cell[r] = ia * (neb + 1) + ib;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real``; only ``"double"`` is requested (see the module docstring)."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            _MODULES_BY_REAL[real] = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",)).get_function(f"cells_{real}")
        return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception as exc:
        logger.debug("_cupy_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def cells_gpu(a: Any, b: Any, ea: Any, eb: Any) -> "tuple[np.ndarray, np.int64] | None":
    """Device form of ``_cells(a, b, ea, eb)``: ``(cell, n_cells)`` with ``cell`` an int64 host array, or None without a CUDA device."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    real = "double"
    a_d = cp.ascontiguousarray(cp.asarray(a, dtype=cp.float64).ravel())  # Intentional float64: values are staged in double to place each in the host's cell
    b_d = cp.ascontiguousarray(cp.asarray(b, dtype=cp.float64).ravel())  # Intentional float64: values are staged in double to place each in the host's cell
    ea_d = cp.ascontiguousarray(cp.asarray(ea, dtype=cp.float64).ravel())  # Intentional float64: the edges are compared in double, as the host does
    eb_d = cp.ascontiguousarray(cp.asarray(eb, dtype=cp.float64).ravel())  # Intentional float64: the edges are compared in double, as the host does
    n = int(a_d.shape[0])
    n_cells = np.int64((ea_d.shape[0] + 1) * (eb_d.shape[0] + 1))
    if n == 0:
        return np.empty(0, dtype=np.int64), n_cells
    cell = cp.empty(n, dtype=cp.int64)
    k = _kernel(cp, real)
    threads = threads_for(k, n)
    k(
        ((n + threads - 1) // threads,),
        (threads,),
        (a_d, b_d, ea_d, np.int64(ea_d.shape[0]), eb_d, np.int64(eb_d.shape[0]), cell, np.int64(n)),
    )
    return cell.get(), n_cells


__all__ = ["cells_gpu"]
