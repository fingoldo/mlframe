"""Multi-core host primitives for the large-column binning the FE stages repeat per column.

``np.searchsorted`` of a 1M-row column against a handful of bin edges is a single-threaded binary search per element (~24 ms); the FE stages do it for
every group / source column. The parallel kernel below does the same comparison-only search across all cores (~5 ms) and returns identical integers: for any
finite edges it is exactly ``np.searchsorted(edges, x, side="right")``, with numpy's NaN rule (a NaN sorts after every edge, so it lands in the last slot).
"""

from __future__ import annotations

from typing import cast

import numpy as np
from numba import njit, prange

from mlframe._numba_parallel_guard import parallel_kernel_entry

# Below this many elements numpy's own call is cheaper than waking the thread pool.
_PARALLEL_MIN_N = 200_000


@njit(parallel=True, nogil=True, cache=True)
def _searchsorted_right_par(edges: np.ndarray, x: np.ndarray, out: np.ndarray) -> None:
    """``out[i] = number of edges <= x[i]`` (a NaN takes the last slot, as numpy places it after every edge)."""
    ne = edges.shape[0]
    for i in prange(x.shape[0]):
        v = x[i]
        if v != v:
            out[i] = ne
            continue
        lo = 0
        hi = ne
        while lo < hi:
            mid = (lo + hi) >> 1
            if edges[mid] <= v:
                lo = mid + 1
            else:
                hi = mid
        out[i] = lo


def searchsorted_right(edges: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``np.searchsorted(edges, x, side="right")`` for ascending 1-D ``edges`` and a 1-D float column, multi-core for large columns."""
    x = np.asarray(x)
    if x.ndim != 1 or x.size < _PARALLEL_MIN_N or x.dtype.kind != "f":
        return np.searchsorted(edges, x, side="right")
    # compare in the common dtype, as np.searchsorted does: float64 edges against a float32 column must not be rounded to float32, or a value lying on an edge changes bin
    common = np.result_type(np.asarray(edges).dtype, x.dtype)
    e = np.ascontiguousarray(edges, dtype=common)
    xc = np.ascontiguousarray(x, dtype=common)
    out = np.empty(xc.shape[0], dtype=np.int64)
    with parallel_kernel_entry():
        _searchsorted_right_par(e, xc, out)
    return out


def count_distinct_int(a: np.ndarray) -> int:
    """Number of distinct values of an integer vector: an O(n) occupancy count for a small value range, ``np.unique`` otherwise (identical result)."""
    a = np.asarray(a).ravel()
    if a.size == 0:
        return 0
    if a.dtype.kind in "iub":
        lo = int(a.min())
        span = int(a.max()) - lo + 1
        if span <= (1 << 22):
            shifted = (a - a.dtype.type(lo)).astype(np.int64) if a.dtype.kind == "u" else a.astype(np.int64, copy=False) - lo
            return int(np.count_nonzero(np.bincount(shifted, minlength=span)))
    return int(np.unique(a).size)


class ContentMemo:
    """Small thread-safe LRU of derived arrays keyed by the CONTENT of the input column (+ a caller tag). Fit-constant columns (the target above all) are
    re-derived by many stages with a fresh copy each time; the result is cached on a content hash and returned as a private copy so a caller can mutate it.
    ``max_entries`` bounds the number of memoised results; the memo starts empty."""

    def __init__(self, max_entries: int = 8) -> None:
        import threading
        from collections import OrderedDict

        self._data: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        self._lock = threading.Lock()
        self._max = int(max_entries)

    def __getstate__(self) -> dict:
        """Pickle only the capacity: the lock cannot be pickled and the memoised arrays are runtime state that a restored object must recompute."""
        return {"_max": self._max}

    def __setstate__(self, state: dict) -> None:
        """Restore an empty memo with a fresh lock."""
        self.__init__(max_entries=int(state["_max"]))  # type: ignore[misc]

    def get_or_compute(self, tag: str, arr: np.ndarray, compute) -> np.ndarray:
        """``compute(arr)`` memoised on ``(tag, dtype, shape, content hash of arr)``."""
        from ._fe_resident_operands import _content_hash

        a = np.ascontiguousarray(np.asarray(arr))
        key = (tag, a.dtype.str, a.shape, int(_content_hash(a)))
        with self._lock:
            hit = self._data.get(key)
            if hit is not None:
                self._data.move_to_end(key)
                return cast(np.ndarray, hit.copy())
            out = np.asarray(compute(a))
            self._data[key] = out.copy()
            while len(self._data) > self._max:
                self._data.popitem(last=False)  # evict-ok: memo; a miss recomputes the value
        return out


def _column_in_matrix(c: np.ndarray) -> "tuple[np.ndarray, int] | None":
    """``(matrix, column index)`` when the 1-D ``c`` is a column view of a C-contiguous ``(n, K)`` matrix (a frame built from a 2-D array), else ``None``."""
    base = c.base
    if not (isinstance(base, np.ndarray) and base.ndim == 2 and base.flags.c_contiguous and c.ndim == 1 and base.shape[0] == c.shape[0] and base.dtype == c.dtype and c.strides[0] == base.strides[0]):
        return None
    off = c.__array_interface__["data"][0] - base.__array_interface__["data"][0]
    item = base.dtype.itemsize
    if off < 0 or off % item or off // item >= base.shape[1]:
        return None
    return base, off // item


def stack_columns(columns: "list[np.ndarray]") -> np.ndarray:
    """``np.ascontiguousarray(np.column_stack(columns))`` for equal-length 1-D columns. Runs of neighbouring columns that are views of one C-contiguous ``(n, K)`` matrix (a frame built from a 2-D array: the
    columns are ``K * itemsize`` bytes apart row to row) are copied from the matrix as a block, row by row (a pass down one such column costs a cache line an element: 8 ms for 500000 rows, 3.3 s for 400
    columns, against 0.2 s for the block copy); the other columns are put together eight at a time through a transposed block (``column_stack`` writes with a stride of the row width: 2.5 to 3 times
    slower). Same values, dtype ``result_type`` of the columns."""
    columns = list(columns)
    k = len(columns)
    if k == 0:
        return np.column_stack(columns)  # numpy's own error for an empty list
    first = np.asarray(columns[0])
    if first.ndim != 1 or any(np.ndim(c) != 1 for c in columns):
        return np.ascontiguousarray(np.column_stack(columns))
    dt = np.result_type(*columns)
    out = np.empty((first.shape[0], k), dtype=dt)
    where = [_column_in_matrix(c) if c.dtype == dt else None for c in columns]
    j = 0
    while j < k:
        w = where[j]
        if w is not None:
            e = j + 1
            while e < k and where[e] is not None and where[e][0] is w[0] and where[e][1] == where[e - 1][1] + 1:
                e += 1
            if e - j >= 2:
                out[:, j:e] = w[0][:, w[1] : w[1] + (e - j)]
                j = e
                continue
        e = j + 1
        while e < k and e - j < 8 and (where[e] is None):
            e += 1
        out[:, j:e] = np.stack(columns[j:e]).T
        j = e
    return out
