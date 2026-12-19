"""Multi-core host primitives for the large-column binning the FE stages repeat per column.

``np.searchsorted`` of a 1M-row column against a handful of bin edges is a single-threaded binary search per element (~24 ms); the FE stages do it for
every group / source column. The parallel kernel below does the same comparison-only search across all cores (~5 ms) and returns identical integers: for any
finite edges it is exactly ``np.searchsorted(edges, x, side="right")``, with numpy's NaN rule (a NaN sorts after every edge, so it lands in the last slot).
"""

from __future__ import annotations

from typing import Any, cast

import numba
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
    # Intentional float64: the accepted input dtypes are the two float widths numpy's searchsorted compares in; the common dtype is taken below
    if x.ndim != 1 or x.size < _PARALLEL_MIN_N or x.dtype not in (np.float32, np.float64):
        return np.searchsorted(edges, x, side="right")
    # compare in the common dtype, as np.searchsorted does: float64 edges against a float32 column must not be rounded to float32, or a value lying on an edge changes bin
    common = np.result_type(np.asarray(edges).dtype, x.dtype)
    e = np.ascontiguousarray(edges, dtype=common)
    xc = np.ascontiguousarray(x, dtype=common)
    out = np.empty(xc.shape[0], dtype=np.int64)
    with parallel_kernel_entry():
        _searchsorted_right_par(e, xc, out)
    return out


#: Below this many queries a plain ``np.searchsorted`` is cheaper than sorting them.
_MANY_QUERIES_MIN = 4096


@njit(nogil=True, cache=True)
def _merge_left_positions(s: np.ndarray, q: np.ndarray, order: np.ndarray, out: np.ndarray) -> None:
    """``out[order[k]]`` = the first position of ``s`` whose value is not below ``q[order[k]]``, walking ``s`` once along the queries in ascending order."""
    j = 0
    n = s.shape[0]
    for k in range(order.shape[0]):
        i = order[k]
        v = q[i]
        while j < n and s[j] < v:
            j += 1
        out[i] = j


def searchsorted_left_many(s: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``np.searchsorted(s, q)`` (side ``left``) for an ascending 1-D integer array ``s`` and many integer queries ``q``: the queries are sorted and ``s`` is walked once.

    numpy searches each query on its own, so a large unsorted query set jumps across a large ``s`` at random (330868 queries into 513591 stored pair codes: 284 ms, against 49 ms sorted and merged).
    Other dtypes and small query sets take numpy's call; the positions are the same integers."""
    s = np.asarray(s)
    q = np.asarray(q)
    if q.ndim != 1 or s.ndim != 1 or q.size < _MANY_QUERIES_MIN or s.dtype.kind not in "iu" or q.dtype != s.dtype:
        return np.searchsorted(s, q)
    out = np.empty(q.shape[0], dtype=np.int64)
    _merge_left_positions(np.ascontiguousarray(s), np.ascontiguousarray(q), np.argsort(q), out)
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


def dense_relabel(ids: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """``(np.unique(ids), np.searchsorted(np.unique(ids), ids))`` for an integer vector: an O(n) occupancy count and one table lookup for a small value range (a 1M-row sort and a binary search
    take 76 ms, the lookup 4 ms), the two numpy calls otherwise (identical results)."""
    ids = np.asarray(ids).ravel()
    if ids.size and ids.dtype.kind in "iu":
        lo = int(ids.min())
        span = int(ids.max()) - lo + 1
        if span <= (1 << 22):
            shifted = ids.astype(np.int64, copy=False) - lo
            present = np.bincount(shifted, minlength=span) > 0
            table = np.cumsum(present) - 1
            return np.flatnonzero(present).astype(ids.dtype) + ids.dtype.type(lo), table[shifted].astype(np.int64, copy=False)
    uniq = np.unique(ids)
    return uniq, np.searchsorted(uniq, ids)


class ContentMemo:
    """Small thread-safe LRU of derived arrays keyed by the CONTENT of the input column (+ a caller tag). Fit-constant columns (the target above all) are
    re-derived by many stages with a fresh copy each time; the result is cached on a content hash and returned as a private copy so a caller can mutate it.
    ``max_entries`` bounds the number of memoised results; the memo starts empty."""

    def __init__(self, max_entries: int = 8) -> None:
        import threading
        from collections import OrderedDict

        self._data: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        self._lock = threading.RLock()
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
        # one re-entrant lock across the lookup, the compute and the store: the test and the write must sit under the same lock, or another thread can
        # insert or evict the key in between. A compute that re-enters this memo on the same thread does not deadlock (RLock).
        with self._lock:
            hit = self._data.get(key)
            if hit is not None:
                self._data.move_to_end(key)
                return cast(np.ndarray, hit.copy())
            out = np.asarray(compute(a))
            self._data[key] = out.copy()
            self._data.move_to_end(key)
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


@njit(cache=True, nogil=True, parallel=True)
def _transpose_blocks_njit(src, dst):
    """``dst[i, j] = src[j, i]`` for ``src`` of shape ``(k, n)`` and ``dst`` of shape ``(n, k)`` (either float width), in 64 x 64 tiles over the row tiles of ``dst`` in parallel."""
    k, n = src.shape
    nt = (n + 63) // 64
    for bt in prange(nt):
        i0 = bt * 64
        i1 = min(n, i0 + 64)
        for j0 in range(0, k, 64):
            j1 = min(k, j0 + 64)
            for j in range(j0, j1):
                for i in range(i0, i1):
                    dst[i, j] = src[j, i]


_FAST_COPY_MIN_ELEMENTS = 1 << 20


def c_contiguous(a: Any, dtype: Any = None) -> np.ndarray:
    """``np.ascontiguousarray(a, dtype=dtype)``; a large column-major float matrix (what ``DataFrame.to_numpy`` and a transposed C matrix give) is copied in tiles in parallel: numpy's strided copy took 1.9 s
    for 30000 x 4000 single precision, 0.15 s here. Same values."""
    # Intentional float64: dtype dispatch, not a cast
    if (
        isinstance(a, np.ndarray)
        and a.ndim == 2
        and a.size >= _FAST_COPY_MIN_ELEMENTS
        and a.flags.f_contiguous
        and not a.flags.c_contiguous
        # Intentional float64: dtype dispatch, not a cast
        and a.dtype in (np.float32, np.float64)
    ):
        out_dt = a.dtype if dtype is None else np.dtype(dtype)
        # Intentional float64: dtype dispatch, not a cast
        if out_dt in (np.float32, np.float64):
            out = np.empty(a.shape, dtype=out_dt)
            _transpose_blocks_njit(a.T, out)
            return out
    return np.ascontiguousarray(a, dtype=dtype)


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
            while e < k:
                nxt, prev = where[e], where[e - 1]
                if nxt is None or prev is None or nxt[0] is not w[0] or nxt[1] != prev[1] + 1:
                    break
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


@njit(cache=True, nogil=True)
def _more_distinct_than_njit(a, cap):
    """Whether the 1-D ``a`` holds more than ``cap`` distinct values, NaN not counted: a scan keeping at most ``cap + 1`` distinct values, which stops at the ``cap + 1``-th."""
    seen = np.empty(cap + 1, dtype=a.dtype)
    k = 0
    for i in range(a.shape[0]):
        v = a[i]
        if v != v:
            continue
        new = True
        for t in range(k):
            if seen[t] == v:
                new = False
                break
        if new:
            if k == cap:
                return True
            seen[k] = v
            k += 1
    return False


def more_distinct_than(a: np.ndarray, cap: int) -> "bool | None":
    """``nunique(dropna=True) > cap`` of a numeric or boolean 1-D array (``-0.0`` and ``0.0`` one value, NaN none, as ``pd.unique``) without hashing the column: a continuous column is decided by its first
    ``cap + 1`` distinct values; ``None`` for an array of another kind (the caller counts with pandas)."""
    if not isinstance(a, np.ndarray) or a.ndim != 1 or a.dtype.kind not in "fiub" or a.dtype.itemsize < 1 or a.dtype == np.float16 or int(cap) < 0:
        return None
    return bool(_more_distinct_than_njit(a.view(np.uint8) if a.dtype.kind == "b" else a, int(cap)))


def rows_of_columns(columns: "list[np.ndarray]", out: "np.ndarray | None" = None) -> np.ndarray:
    """The equal-length 1-D ``columns`` as the rows of one C-contiguous ``(k, n)`` array (``np.stack(columns)``). Columns that are views of one C-contiguous ``(n, K)`` frame matrix (a frame built from
    a 2-D array, ``K * itemsize`` bytes apart) are copied by the tiled transpose, a cache line shared by 16 neighbouring columns instead of one used per element (500000 x 1000: 9 s for ``np.stack``
    of the strided columns, 0.6 s tiled); the other columns are copied one by one. Same values and dtype as ``np.stack``.

    ``out``: a C-contiguous ``(k, n)`` array of the result dtype to fill and return instead of a new one. A caller that walks a wide frame in chunks reuses one: a fresh chunk is first-touch memory,
    and on Windows those page faults cost as much as the transpose (4000 columns of 100000 float32 rows in 64-column chunks: 0.63 s fresh, 0.29 s into one buffer)."""
    columns = [np.asarray(c) for c in columns]
    k = len(columns)
    if k == 0:
        return np.stack(columns)  # numpy's own error for an empty list
    dt = np.result_type(*columns)
    n = int(columns[0].shape[0])
    if out is None or out.shape != (k, n) or out.dtype != dt or not out.flags.c_contiguous:
        out = np.empty((k, n), dtype=dt)
    groups: dict = {}
    for j, c in enumerate(columns):
        w = _column_in_matrix(c) if c.dtype == dt and c.ndim == 1 else None
        if w is None:
            out[j] = c
        else:
            groups.setdefault(id(w[0]), (w[0], [], []))[1].append(j)
            groups[id(w[0])][2].append(w[1])
    for base, rows, idx in groups.values():
        if len(rows) < 8:
            for j, i in zip(rows, idx):
                out[j] = base[:, i]
            continue
        with parallel_kernel_entry():  # callers fan out over threads (the k-fold OOF MI scorer)
            if _consecutive(idx) and _consecutive(rows):
                _tiled_transpose_run_njit(base, int(idx[0]), out[rows[0] : rows[0] + len(rows)])
            else:
                _tiled_transpose_rows_inner(base, np.asarray(idx, dtype=np.int64), np.asarray(rows, dtype=np.int64), out)  # straight into ``out``: no staging copy of the group
    return out


def _consecutive(values: list) -> bool:
    """Whether the integers ``values`` run ``v, v + 1, v + 2, ...``."""
    first = values[0]
    return all(v == first + t for t, v in enumerate(values))


@numba.njit(cache=True, nogil=True, parallel=True)
def _tiled_transpose_run_njit(base, c0, out):
    """``out[j, i] = base[i, c0 + j]``: the consecutive columns ``c0 .. c0 + len(out) - 1`` of the C-contiguous ``base`` as the rows of ``out``, in ``_ROW_INNER_TILE``-row tiles of 16 columns, each
    output row of a tile written in one run. Without the per-element column and destination lookups of ``_tiled_transpose_rows_inner`` the copy reaches the memory bandwidth: 168 columns of a
    100000 x 10000 float32 matrix took 20.4 ms there, 11.5 ms here."""
    n = base.shape[0]
    k = out.shape[0]
    tile = _ROW_INNER_TILE
    for bt in prange((n + tile - 1) // tile):
        r0 = bt * tile
        r1 = min(n, r0 + tile)
        for j0 in range(0, k, 16):
            j1 = min(k, j0 + 16)
            for j in range(j0, j1):
                c = c0 + j
                for i in range(r0, r1):
                    out[j, i] = base[i, c]


@numba.njit(cache=True, nogil=True, parallel=True)
def _tiled_transpose_rows_njit(base, idx, dest, out):
    """``out[dest[j], i] = base[i, idx[j]]``: :func:`_tiled_transpose_njit` writing each column to the row ``dest[j]`` of a larger ``out``."""
    n = base.shape[0]
    k = idx.shape[0]
    for bt in prange((n + 2047) // 2048):
        r0 = bt * 2048
        r1 = min(n, r0 + 2048)
        for j0 in range(0, k, 16):
            for j in range(j0, min(k, j0 + 16)):
                c = idx[j]
                d = dest[j]
                for i in range(r0, r1):
                    out[d, i] = base[i, c]


@numba.njit(cache=True, nogil=True, parallel=True)
def _gather_rows_of_columns_njit(base, idx, dest, rows, out):
    """``out[dest[j], i] = base[rows[i], idx[j]]``: the rows ``rows`` of the columns ``idx`` of the row-major ``(n, K)`` matrix as rows of ``out``, in tiles of 256 picked rows x 16 columns (one cache
    line of a picked row of ``base`` serves 16 neighbouring columns)."""
    m = rows.shape[0]
    k = idx.shape[0]
    for bt in prange((m + 255) // 256):
        r0 = bt * 256
        r1 = min(m, r0 + 256)
        for j0 in range(0, k, 16):
            for j in range(j0, min(k, j0 + 16)):
                c = idx[j]
                d = dest[j]
                for i in range(r0, r1):
                    out[d, i] = base[rows[i], c]


def rows_of_columns_at(columns: "list[np.ndarray]", rows: np.ndarray, dtype: Any) -> np.ndarray:
    """``np.stack([np.asarray(c, dtype=dtype)[rows] for c in columns])``: the rows ``rows`` of the equal-length 1-D ``columns`` as the rows of one C-contiguous ``(k, len(rows))`` array of ``dtype``.

    Columns that are views of one C-contiguous ``(n, K)`` frame matrix of ``dtype`` (a frame built from a 2-D array) are read a picked row at a time across 16 neighbouring columns; gathering each strided
    column on its own touched a cache line per element (the 30000 rows of each of 10000 columns, 40 KB apart, in the pre-screen of a 100000 x 10000 fit). The other columns are cast and gathered one
    by one. Same values as the stack."""
    dt = np.dtype(dtype)
    pick = np.ascontiguousarray(rows, dtype=np.int64)
    out = np.empty((len(columns), pick.shape[0]), dtype=dt)
    groups: dict = {}
    for j, c in enumerate(columns):
        arr = np.asarray(c)
        w = _column_in_matrix(arr) if arr.dtype == dt and arr.ndim == 1 else None
        if w is None:
            out[j] = np.asarray(arr, dtype=dt)[pick]
        else:
            groups.setdefault(id(w[0]), (w[0], [], []))[1].append(j)
            groups[id(w[0])][2].append(w[1])
    for base, dest, idx in groups.values():
        if pick.size and (int(pick.min()) < 0 or int(pick.max()) >= base.shape[0]):
            raise IndexError(f"row index out of range for {base.shape[0]} rows")
        with parallel_kernel_entry():
            _gather_rows_of_columns_inner(base, np.asarray(idx, dtype=np.int64), np.asarray(dest, dtype=np.int64), pick, out)
    return out


@numba.njit(cache=True, nogil=True, parallel=True)
def _tiled_transpose_njit(base, idx, out):
    """``out[j, i] = base[i, idx[j]]``: the columns ``idx`` of the row-major ``(n, K)`` matrix as contiguous rows, copied in tiles of 2048 rows x 16 columns so each cache line is used by the neighbouring columns."""
    n = base.shape[0]
    k = idx.shape[0]
    for bt in prange((n + 2047) // 2048):
        r0 = bt * 2048
        r1 = min(n, r0 + 2048)
        for j0 in range(0, k, 16):
            for j in range(j0, min(k, j0 + 16)):
                c = idx[j]
                for i in range(r0, r1):
                    out[j, i] = base[i, c]


@numba.njit(cache=True, nogil=True, parallel=True)
def _scatter_columns_to_rows_njit(base, src, dst, out):
    """``out[dst[j], i] = base[i, src[j]]``: the columns ``src`` of the row-major ``(n, K)`` matrix written as the rows ``dst`` of ``out``, in tiles of 2048 rows x 16 columns (one cache line of ``base`` per
    16 neighbouring columns)."""
    n = base.shape[0]
    k = src.shape[0]
    for bt in prange((n + 2047) // 2048):
        r0 = bt * 2048
        r1 = min(n, r0 + 2048)
        for j0 in range(0, k, 16):
            for j in range(j0, min(k, j0 + 16)):
                c = src[j]
                d = dst[j]
                for i in range(r0, r1):
                    out[d, i] = base[i, c]


#: Rows per tile of the row-inner transposes: each picked row's cache line of 16 neighbouring columns is read once while the 16 output rows advance together. The column-at-a-time tile (a
#: 2048-row walk down one column, then the next) touched a new page per row for each of the 16 columns: 100000 rows x 168 columns of a 4000-column float32 matrix took 41.6 ms, 13.5 ms row-inner.
_ROW_INNER_TILE = 128


@numba.njit(cache=True, nogil=True, parallel=True)
def _tiled_transpose_rows_inner(base, idx, dest, out):
    """``_tiled_transpose_rows_njit`` (``out[dest[j], i] = base[i, idx[j]]``) reading each row of a tile across its 16 columns before the next row."""
    n = base.shape[0]
    k = idx.shape[0]
    tile = _ROW_INNER_TILE
    for bt in prange((n + tile - 1) // tile):
        r0 = bt * tile
        r1 = min(n, r0 + tile)
        for j0 in range(0, k, 16):
            j1 = min(k, j0 + 16)
            for i in range(r0, r1):
                for j in range(j0, j1):
                    out[dest[j], i] = base[i, idx[j]]


@numba.njit(cache=True, nogil=True)
def tiled_transpose_serial(base: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
    """``out[j, i] = base[i, idx[j]]`` on the calling thread, each row of a ``_ROW_INNER_TILE``-row tile read across its 16 columns before the next row: the ``_tiled_transpose_inner`` copy for a caller
    that is itself one of a pool's workers (a ``parallel=True`` kernel there nests thread pools or waits on the entry lock)."""
    n = base.shape[0]
    k = idx.shape[0]
    tile = _ROW_INNER_TILE
    for r0 in range(0, n, tile):
        r1 = min(n, r0 + tile)
        for j0 in range(0, k, 16):
            j1 = min(k, j0 + 16)
            for i in range(r0, r1):
                for j in range(j0, j1):
                    out[j, i] = base[i, idx[j]]


@numba.njit(cache=True, nogil=True, parallel=True)
def _tiled_transpose_inner(base, idx, out):
    """``_tiled_transpose_njit`` (``out[j, i] = base[i, idx[j]]``) reading each row of a tile across its 16 columns before the next row."""
    n = base.shape[0]
    k = idx.shape[0]
    tile = _ROW_INNER_TILE
    for bt in prange((n + tile - 1) // tile):
        r0 = bt * tile
        r1 = min(n, r0 + tile)
        for j0 in range(0, k, 16):
            j1 = min(k, j0 + 16)
            for i in range(r0, r1):
                for j in range(j0, j1):
                    out[j, i] = base[i, idx[j]]


@numba.njit(cache=True, nogil=True, parallel=True)
def _gather_rows_of_columns_inner(base, idx, dest, rows, out):
    """``_gather_rows_of_columns_njit`` (``out[dest[j], i] = base[rows[i], idx[j]]``) reading each picked row across its 16 columns before the next picked row."""
    m = rows.shape[0]
    k = idx.shape[0]
    tile = _ROW_INNER_TILE
    for bt in prange((m + tile - 1) // tile):
        r0 = bt * tile
        r1 = min(m, r0 + tile)
        for j0 in range(0, k, 16):
            j1 = min(k, j0 + 16)
            for i in range(r0, r1):
                r = rows[i]
                for j in range(j0, j1):
                    out[dest[j], i] = base[r, idx[j]]


@numba.njit(cache=True, nogil=True, parallel=True)
def _scatter_columns_to_rows_inner(base, src, dst, out):
    """``_scatter_columns_to_rows_njit`` (``out[dst[j], i] = base[i, src[j]]``) reading each row of a tile across its 16 columns before the next row."""
    n = base.shape[0]
    k = src.shape[0]
    tile = _ROW_INNER_TILE
    for bt in prange((n + tile - 1) // tile):
        r0 = bt * tile
        r1 = min(n, r0 + tile)
        for j0 in range(0, k, 16):
            j1 = min(k, j0 + 16)
            for i in range(r0, r1):
                for j in range(j0, j1):
                    out[dst[j], i] = base[i, src[j]]


def column_contiguous_frame(X: Any, free_bytes: int, max_share: float = 0.25) -> Any:
    """``X`` with every float column that is a strided view of one frame matrix made contiguous (a frame built from a 2-D array keeps its columns ``K * itemsize`` bytes apart, and every pass down such a
    column costs a cache line an element: a full fit at 300000 x 500 took 207-219 s on it against 158-168 s on the same frame with contiguous columns, same selection). The columns are copied by a tiled
    transpose (0.3 s for 800 MB; ``DataFrame.copy`` took 3.9 s) into one new ``(k, n)`` array the new frame views, the other columns are shared with ``X``. ``X`` itself is returned when it has nothing
    to fix or the copy would take more than ``max_share`` of ``free_bytes`` of host memory."""
    import pandas as pd

    if not isinstance(X, pd.DataFrame) or X.shape[1] < 8 or X.shape[0] < 50_000:
        return X
    from ._fe_frame_ops import _pandas_column_array

    arrays = {}
    for c in X.columns:
        raw = _pandas_column_array(X, c)  # the backing array without a Series per column (3 Series a column cost 0.1 s at 1000 columns)
        if raw is None:
            arrays[c] = X[c].to_numpy() if not hasattr(X[c].dtype, "categories") and X[c].dtype.kind == "f" else None
        else:
            arrays[c] = raw if type(raw) is np.ndarray and raw.dtype.kind == "f" else None
    groups: dict = {}
    for c, a in arrays.items():
        if a is not None:
            w = _column_in_matrix(a)
            if w is not None:
                groups.setdefault(id(w[0]), (w[0], []))[1].append((c, w[1]))
    todo = [(base, cols) for base, cols in groups.values() if len(cols) >= 8]
    need = sum(len(cols) * base.shape[0] * base.dtype.itemsize for base, cols in todo)
    if not todo or need > max_share * free_bytes:
        return X
    fixed: dict = {}
    for base, cols in todo:
        out = np.empty((len(cols), base.shape[0]), dtype=base.dtype)
        _tiled_transpose_inner(base, np.array([i for _c, i in cols], dtype=np.int64), out)
        for j, (c, _i) in enumerate(cols):
            fixed[c] = (out, j)
    # the new frame is made of a FEW blocks: every run of neighbouring fixed columns is one ``(run, n)`` block (a frame of 400 one-column blocks is slower to read and to concatenate than the one it
    # replaces), the columns between runs stay the original Series
    pieces: list = []
    run: list = []
    def flush() -> None:
        """Close the run of fixed columns as one block-backed frame."""
        if run:
            out_arr, j0 = fixed[run[0]]
            pieces.append(pd.DataFrame(out_arr[j0 : j0 + len(run)].T, index=X.index, columns=list(run), copy=False))
            run.clear()

    for c in X.columns:
        f = fixed.get(c)
        if f is not None and (not run or (f[0] is fixed[run[-1]][0] and f[1] == fixed[run[-1]][1] + 1)):
            run.append(c)
            continue
        flush()
        if f is not None:
            run.append(c)
        else:
            pieces.append(X[c].to_frame())
    flush()
    return pd.concat(pieces, axis=1, copy=False)


@njit(parallel=True, nogil=True, cache=True)
def _gather_columns_rowmajor(arr: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
    """``out[i, j] = arr[i, idx[j]]`` for a row-major ``arr``, threads over blocks of rows (each row's selected entries are read in one pass)."""
    n, k = out.shape
    n_blocks = (n + _GATHER_ROWS - 1) // _GATHER_ROWS
    for b in prange(n_blocks):
        lo = b * _GATHER_ROWS
        hi = min(n, lo + _GATHER_ROWS)
        for i in range(lo, hi):
            for j in range(k):
                out[i, j] = arr[i, idx[j]]


@njit(parallel=True, nogil=True, cache=True)
def _gather_columns_colmajor(arr: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
    """``out[i, j] = arr[i, idx[j]]`` for a column-major ``arr``: a block of rows of one source column is read contiguously, then written down its output column."""
    n, k = out.shape
    n_blocks = (n + _GATHER_ROWS - 1) // _GATHER_ROWS
    for b in prange(n_blocks):
        lo = b * _GATHER_ROWS
        hi = min(n, lo + _GATHER_ROWS)
        for j in range(k):
            c = idx[j]
            for i in range(lo, hi):
                out[i, j] = arr[i, c]


@njit(parallel=True, nogil=True, cache=True)
def _gather_rows_columns_rowmajor(arr: np.ndarray, rows: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
    """``out[i, j] = arr[rows[i], idx[j]]`` for a row-major ``arr``: :func:`_gather_columns_rowmajor` reading the picked rows."""
    n, k = out.shape
    n_blocks = (n + _GATHER_ROWS - 1) // _GATHER_ROWS
    for b in prange(n_blocks):
        lo = b * _GATHER_ROWS
        hi = min(n, lo + _GATHER_ROWS)
        for i in range(lo, hi):
            r = rows[i]
            for j in range(k):
                out[i, j] = arr[r, idx[j]]


@njit(parallel=True, nogil=True, cache=True)
def _gather_rows_columns_colmajor(arr: np.ndarray, rows: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
    """``out[i, j] = arr[rows[i], idx[j]]`` for a column-major ``arr``: :func:`_gather_columns_colmajor` reading the picked rows (forward through each column when ``rows`` is sorted)."""
    n, k = out.shape
    n_blocks = (n + _GATHER_ROWS - 1) // _GATHER_ROWS
    for b in prange(n_blocks):
        lo = b * _GATHER_ROWS
        hi = min(n, lo + _GATHER_ROWS)
        for j in range(k):
            c = idx[j]
            for i in range(lo, hi):
                out[i, j] = arr[rows[i], c]


@njit(parallel=True, nogil=True, cache=True)
def _gather_rows_columns_into(arr: np.ndarray, rows: np.ndarray, idx: np.ndarray, dest: np.ndarray, out: np.ndarray) -> None:
    """``out[i, dest[j]] = arr[rows[i], idx[j]]`` for a row-major ``arr``: the picked rows of a group of its columns written into their columns of a wider ``out``, threads over blocks of rows."""
    m = rows.shape[0]
    k = idx.shape[0]
    n_blocks = (m + _GATHER_ROWS - 1) // _GATHER_ROWS
    for b in prange(n_blocks):
        lo = b * _GATHER_ROWS
        hi = min(m, lo + _GATHER_ROWS)
        for i in range(lo, hi):
            r = rows[i]
            for j in range(k):
                out[i, dest[j]] = arr[r, idx[j]]


@njit(parallel=True, nogil=True, cache=True)
def _gather_columns_into_rowmajor(arr: np.ndarray, idx: np.ndarray, dest: np.ndarray, out: np.ndarray) -> None:
    """``out[i, dest[j]] = arr[i, idx[j]]`` for a row-major ``arr`` and ``out`` of the same row count: blocks of rows in parallel, each row read along its picked columns and written along ``dest``."""
    n = out.shape[0]
    k = idx.shape[0]
    n_blocks = (n + _GATHER_ROWS - 1) // _GATHER_ROWS
    for b in prange(n_blocks):
        lo = b * _GATHER_ROWS
        hi = min(n, lo + _GATHER_ROWS)
        for i in range(lo, hi):
            for j in range(k):
                out[i, dest[j]] = arr[i, idx[j]]


#: Fewest columns of one frame matrix worth a parallel gather in ``gather_frame_columns_into`` (fewer go through the caller's own copy).
_FRAME_GATHER_MIN_COLUMNS = 8


def gather_frame_columns_into(columns: "list[np.ndarray]", out: np.ndarray) -> "list[int]":
    """Fill the columns of the C-contiguous ``(n, k)`` ``out`` that are views of one C-contiguous ``(n, K)`` frame matrix of ``out``'s dtype (a frame built from a 2-D array holds its columns ``K``
    values apart), by a parallel row-block gather per matrix; returns the positions it did not fill, for the caller to copy.

    A column-by-column copy of such views reads a cache line per element and writes with a stride of ``k``: 0.44 s for 167 float32 columns of 100000 rows, done 60 times in a 100000 x 10000 fit.
    """
    k = len(columns)
    if out.ndim != 2 or not out.flags.c_contiguous or out.dtype not in _GATHER_DTYPES or out.shape[1] != k:
        return list(range(k))
    groups: dict = {}
    rest: "list[int]" = []
    for j, c in enumerate(columns):
        a = np.asarray(c)
        w = _column_in_matrix(a) if a.dtype == out.dtype and a.ndim == 1 and a.shape[0] == out.shape[0] else None
        if w is None:
            rest.append(j)
        else:
            groups.setdefault(id(w[0]), (w[0], [], []))[1].append(j)
            groups[id(w[0])][2].append(w[1])
    for base, dest, idx in groups.values():
        if len(dest) < _FRAME_GATHER_MIN_COLUMNS:
            rest.extend(dest)
            continue
        with parallel_kernel_entry():
            _gather_columns_into_rowmajor(base, np.asarray(idx, dtype=np.int64), np.asarray(dest, dtype=np.int64), out)
    rest.sort()
    return rest


def columns_at_rows(columns: "list[np.ndarray]", rows: Any, dtype: Any) -> np.ndarray:
    """``np.column_stack([np.asarray(c, dtype=dtype)[rows] for c in columns])`` as a C-contiguous ``(len(rows), k)`` array: the rows ``rows`` of the equal-length 1-D ``columns`` as its columns.

    Columns that are views of one C-contiguous ``(n, K)`` matrix of ``dtype`` (the columns of a frame built from a 2-D array) are gathered from it in one parallel pass, a picked row read across all of
    them; the dominant-candidate screen took the 30000 sample rows of a 100000 x 10000 frame through a row-subsampled frame and a stack of its columns instead (0.43 s a block of 559 columns, 0.86 s
    of stacking a block in the fit). The other columns are cast and gathered one by one."""
    dt = np.dtype(dtype)
    pick = np.ascontiguousarray(rows, dtype=np.int64)
    out = np.empty((pick.shape[0], len(columns)), dtype=dt)
    groups: dict = {}
    for j, c in enumerate(columns):
        arr = np.asarray(c)
        w = _column_in_matrix(arr) if arr.dtype == dt and arr.ndim == 1 else None
        if w is None:
            out[:, j] = np.asarray(arr, dtype=dt)[pick]
        else:
            groups.setdefault(id(w[0]), (w[0], [], []))[1].append(j)
            groups[id(w[0])][2].append(w[1])
    for base, dest, idx in groups.values():
        if pick.size and (int(pick.min()) < 0 or int(pick.max()) >= base.shape[0]):
            raise IndexError(f"row index out of range for {base.shape[0]} rows")
        with parallel_kernel_entry():
            _gather_rows_columns_into(base, pick, np.asarray(idx, dtype=np.int64), np.asarray(dest, dtype=np.int64), out)
    return out


#: rows of one gather block (a block of one source column is 4 KB of float32: a cache-friendly unit that still leaves many blocks per thread)
_GATHER_ROWS = 1024
_GATHER_DTYPES = frozenset(np.dtype(t) for t in ("float32", "float64", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"))  # no float16: numba has no host float16. Intentional float64: the input dtypes the gather accepts, not a cast


def _wrapped_index(index: np.ndarray, size: int) -> "np.ndarray | None":
    """An integer index as non-negative int64 positions into an axis of ``size``; ``None`` when one is out of range (the caller lets numpy raise its own error)."""
    pos = np.ascontiguousarray(index, dtype=np.int64)
    if pos.size and (int(pos.min()) < -size or int(pos.max()) >= size):
        return None
    return np.where(pos < 0, pos + size, pos)


def _take_rows_columns(arr: np.ndarray, idx: Any, rows: Any) -> np.ndarray:
    """``np.ascontiguousarray(arr[rows][:, idx])`` read in one parallel pass over the picked rows of the picked columns, without the row copy of every column of ``arr``; any index other than a 1-D
    integer one, another dtype or a non-contiguous ``arr`` keeps the numpy path."""
    pick = np.asarray(rows)
    index = np.asarray(idx) if not isinstance(idx, slice) else None
    fast = (
        arr.ndim == 2 and index is not None and index.ndim == 1 and index.dtype.kind in "iu" and pick.ndim == 1 and pick.dtype.kind in "iu"
        and arr.dtype in _GATHER_DTYPES and (arr.flags.c_contiguous or arr.flags.f_contiguous)
    )
    r = _wrapped_index(pick, arr.shape[0]) if fast else None
    c = _wrapped_index(index, arr.shape[1]) if r is not None else None
    if c is None:
        return np.ascontiguousarray(arr[pick][:, idx])  # numpy's own result, or its IndexError
    out = np.empty((r.shape[0], c.shape[0]), dtype=arr.dtype)
    with parallel_kernel_entry():
        (_gather_rows_columns_rowmajor if arr.flags.c_contiguous else _gather_rows_columns_colmajor)(arr, r, c, out)
    return out


@njit(parallel=True, nogil=True, cache=True)
def _copy_column_run_njit(arr: np.ndarray, c0: int, out: np.ndarray) -> None:
    """``out[i, t] = arr[i, c0 + t]``: the consecutive columns ``c0 .. c0 + out.shape[1] - 1`` of the C-contiguous ``arr``, tiles of 256 rows in parallel, one contiguous run of each row copied."""
    n = out.shape[0]
    m = out.shape[1]
    for bt in prange((n + 255) // 256):
        for i in range(bt * 256, min(n, (bt + 1) * 256)):
            for t in range(m):
                out[i, t] = arr[i, c0 + t]


def take_columns(arr: np.ndarray, idx: Any, rows: Any = None) -> np.ndarray:
    """``np.ascontiguousarray(arr[:, idx])`` for a 2-D ``arr``: an integer index gathers the columns on all cores (8 to 14 times faster than ``np.take`` along the column axis at 100000 x 500 float32, the same
    bytes; on int8 codes 100000 x 10000, 3000 columns: 0.07 s against 1.1 s for ``np.take`` and 11.5 s for ``arr[:, idx]``), and so does a slice of unit step whose view is not C-contiguous; a mask,
    another slice, other dtype or other index keeps the numpy path.
    ``rows``: only those rows, ``np.ascontiguousarray(arr[rows][:, idx])`` without copying the rows of the columns not taken."""
    if rows is not None:
        return _take_rows_columns(arr, idx, rows)
    if isinstance(idx, slice) and getattr(arr, "ndim", 0) == 2 and idx.step in (None, 1):
        # a run of columns: the view itself when it is already C-contiguous (as ``np.ascontiguousarray`` returns it), else the parallel gather (the single-threaded copy of a strided block was
        # 16 ms for 82 float32 columns of 100000 rows, paid before every device upload)
        view = arr[:, idx]
        if view.flags.c_contiguous:
            return view
        start, stop, _step = idx.indices(int(arr.shape[1]))
        width = max(0, stop - start)
        if arr.flags.c_contiguous and arr.dtype in _GATHER_DTYPES and arr.shape[0] * width >= 1 << 20:
            out = np.empty((arr.shape[0], width), dtype=arr.dtype)
            with parallel_kernel_entry():
                _copy_column_run_njit(arr, start, out)  # one contiguous run a row, no column index: 6.4 ms against 10.9 for the gather and 17.3 for numpy (82 of 2000 float32 columns, 100000 rows)
            return out
        idx = np.arange(start, stop, dtype=np.int64)
    index = np.asarray(idx) if not isinstance(idx, slice) else None
    if arr.ndim != 2 or index is None or index.ndim != 1 or index.dtype.kind not in "iu":
        return np.ascontiguousarray(arr[:, idx])
    if arr.dtype not in _GATHER_DTYPES or not (arr.flags.c_contiguous or arr.flags.f_contiguous) or arr.shape[0] * index.shape[0] < 1 << 20:
        return np.take(arr, index, axis=1)
    cols = np.ascontiguousarray(index, dtype=np.int64)
    n_cols = arr.shape[1]
    if cols.size and (int(cols.min()) < -n_cols or int(cols.max()) >= n_cols):
        return np.take(arr, index, axis=1)  # raises numpy's own IndexError
    cols = np.where(cols < 0, cols + n_cols, cols)
    out = np.empty((arr.shape[0], cols.shape[0]), dtype=arr.dtype)
    with parallel_kernel_entry():
        (_gather_columns_rowmajor if arr.flags.c_contiguous else _gather_columns_colmajor)(arr, cols, out)
    return out


def columns_as_rows(arr: np.ndarray, idx: Any, dtype: Any = None) -> np.ndarray:
    """``np.ascontiguousarray(arr[:, idx].T, dtype=dtype)``: the columns ``idx`` (an integer index or a unit-step slice) of the 2-D ``arr`` as the rows of one C-contiguous ``(k, n)`` array.

    For a C-contiguous ``arr`` the tiled transpose reads each row of a tile across 16 neighbouring columns; numpy's gather and transpose touched a cache line per element. On 100000 x 10009 int8
    codes: 671 scattered columns 63 ms against 850 ms, a run of them 43 ms against 1304 ms, and with an int32 cast 78 ms against 1389 ms; the same values. Any other layout, dtype or index keeps
    the numpy expression (and its own ``IndexError``)."""
    dt = np.dtype(arr.dtype if dtype is None else dtype)
    start, cols = 0, None
    if getattr(arr, "ndim", 0) != 2:
        return np.ascontiguousarray(arr[:, idx].T, dtype=dt)
    if isinstance(idx, slice):
        if idx.step not in (None, 1):
            return np.ascontiguousarray(arr[:, idx].T, dtype=dt)
        start, stop, _step = idx.indices(int(arr.shape[1]))
        width = max(0, stop - start)
    else:
        index = np.asarray(idx)
        if index.ndim != 1 or index.dtype.kind not in "iu":
            return np.ascontiguousarray(arr[:, idx].T, dtype=dt)
        cols = _wrapped_index(index, int(arr.shape[1]))
        if cols is None:
            return np.ascontiguousarray(arr[:, idx].T, dtype=dt)  # numpy's own IndexError
        width = int(cols.shape[0])
        if width and int(cols[-1]) - int(cols[0]) == width - 1 and bool(np.all(np.diff(cols) == 1)):
            start, cols = int(cols[0]), None
    if not (arr.flags.c_contiguous and arr.dtype in _GATHER_DTYPES and dt in _GATHER_DTYPES and width >= 8 and arr.shape[0] * width >= 1 << 16):
        return np.ascontiguousarray(arr[:, idx].T, dtype=dt)
    out = np.empty((width, arr.shape[0]), dtype=dt)
    with parallel_kernel_entry():
        if cols is None:
            _tiled_transpose_run_njit(arr, int(start), out)
        else:
            _tiled_transpose_inner(arr, cols, out)
    return out


@njit(parallel=True, nogil=True, cache=True)
def _finite_columns_colmajor(X: np.ndarray, out: np.ndarray) -> None:
    """``out[j]``: every row of column ``j`` is finite (columns in parallel, each walked down its own contiguous memory; stops at its first non-finite value)."""
    n, k = X.shape
    for j in prange(k):
        ok = True
        for i in range(n):
            if not np.isfinite(X[i, j]):
                ok = False
                break
        out[j] = ok


@njit(parallel=True, nogil=True, cache=True)
def _finite_columns_rowmajor(X: np.ndarray, out: np.ndarray) -> None:
    """``out[j]`` for a row-major ``X``: column blocks in parallel, each walking the rows of its block (consecutive reads within a row)."""
    n, k = X.shape
    block = 64
    for b in prange((k + block - 1) // block):
        j0 = b * block
        j1 = min(k, j0 + block)
        for j in range(j0, j1):
            out[j] = True
        for i in range(n):
            for j in range(j0, j1):
                if out[j] and not np.isfinite(X[i, j]):
                    out[j] = False


@njit(nogil=True, cache=True)
def _finite_any_all(x: np.ndarray) -> tuple:
    """``(any finite, all finite)`` of a 1-D array in one pass, stopping once both are known."""
    any_f = False
    all_f = True
    for i in range(x.shape[0]):
        if np.isfinite(x[i]):
            any_f = True
            if not all_f:
                break
        else:
            all_f = False
            if any_f:
                break
    return any_f, all_f


def finite_any_all(x: Any) -> "tuple[bool, bool]":
    """``(np.isfinite(x).any(), np.isfinite(x).all())`` of a 1-D float array without the boolean temporary and without the interpreter lock (a column scan
    per worker thread inside an edge pool); other dtypes take the numpy expression."""
    a = np.asarray(x)
    # Intentional float64: dtype dispatch, not a cast
    if a.ndim == 1 and a.dtype in (np.float32, np.float64) and a.size:
        r = _finite_any_all(a)
        return bool(r[0]), bool(r[1])
    m = np.isfinite(a)
    return bool(m.any()), bool(m.all())


def finite_columns(X: Any) -> np.ndarray:
    """``np.isfinite(X).all(axis=0)`` for a 2-D array without the ``X``-sized boolean temporary (57 MB at 30000 x 2000 float32, made once per scorer thread by the batch scorers, which ran
    out of host RAM in the fit). Integer and boolean arrays are finite everywhere; other dtypes take the numpy expression."""
    A = np.asarray(X)
    if A.ndim != 2:
        return np.asarray(np.isfinite(A).all(axis=0))
    if A.dtype.kind in "iub":
        return np.ones(A.shape[1], dtype=np.bool_)
    # Intentional float64: dtype dispatch, not a cast
    if A.dtype not in (np.float32, np.float64) or A.size == 0:
        return np.asarray(np.isfinite(A).all(axis=0))
    out = np.empty(A.shape[1], dtype=np.bool_)
    if A.flags.f_contiguous or not A.flags.c_contiguous:
        _finite_columns_colmajor(A, out)
    else:
        _finite_columns_rowmajor(A, out)
    return out


@njit(parallel=True, nogil=True, cache=True)
def _finite_columns_rowmajor_at(base: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
    """``out[j]``: every row of column ``idx[j]`` of the row-major ``base`` is finite (blocks of 64 picked columns in parallel, each walking the rows; a row's picked values share cache lines)."""
    n = base.shape[0]
    k = idx.shape[0]
    block = 64
    for b in prange((k + block - 1) // block):
        j0 = b * block
        j1 = min(k, j0 + block)
        for j in range(j0, j1):
            out[j] = True
        for i in range(n):
            for j in range(j0, j1):
                if out[j] and not np.isfinite(base[i, idx[j]]):
                    out[j] = False


def _column_in_fmatrix(c: np.ndarray) -> "tuple[np.ndarray, int] | None":
    """``(matrix, column index)`` when the contiguous 1-D ``c`` is a column of an F-contiguous ``(n, K)`` matrix (the frame of a pandas that copies the array it is built from keeps its block so: every
    column contiguous), else ``None``."""
    base = c.base
    if not (isinstance(base, np.ndarray) and base.ndim == 2 and base.flags.f_contiguous and c.ndim == 1 and base.shape[0] == c.shape[0] and base.dtype == c.dtype and c.flags.c_contiguous):
        return None
    off = c.__array_interface__["data"][0] - base.__array_interface__["data"][0]
    step = base.dtype.itemsize * int(base.shape[0])
    if off < 0 or step == 0 or off % step or off // step >= base.shape[1]:
        return None
    return base, off // step


@njit(parallel=True, nogil=True, cache=True)
def _finite_columns_colmajor_at(base: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
    """``out[j]``: every row of column ``idx[j]`` of the column-major ``base`` is finite (the picked columns in parallel, each read down its contiguous memory until its first non-finite value)."""
    n = base.shape[0]
    for j in prange(idx.shape[0]):
        c = idx[j]
        ok = True
        for i in range(n):
            if not np.isfinite(base[i, c]):
                ok = False
                break
        out[j] = ok


def columns_all_finite(columns: "list[np.ndarray]") -> np.ndarray:
    """``[np.isfinite(c).all() for c in columns]`` of 1-D arrays. Float columns that are views of one C-contiguous ``(n, K)`` frame matrix are checked by one row-major pass over it: a column read on its
    own strides ``K * itemsize`` bytes per value, a cache line (and at 10000 columns a page) per element. Columns of one F-contiguous matrix are checked in parallel, each down its own memory (one
    after another on the calling thread they were 0.12 s for 1000 columns of 100000 rows)."""
    from ._fit_finite_memo import cached_column_flags

    k = len(columns)
    out = np.empty(k, dtype=np.bool_)
    groups: dict = {}
    for j, c in enumerate(columns):
        a = np.asarray(c)
        w, major = None, "C"
        if a.ndim == 1 and a.dtype.kind == "f":
            w = _column_in_matrix(a)
            if w is None:
                w, major = _column_in_fmatrix(a), "F"
        if w is None:
            out[j] = finite_any_all(a)[1] if a.size else True
        else:
            g = groups.setdefault((id(w[0]), major), (w[0], major, [], []))
            g[2].append(j)
            g[3].append(w[1])
    for base, major, js, idx in groups.values():
        if len(js) < 8:
            for j, i in zip(js, idx):
                out[j] = finite_any_all(base[:, i])[1]
            continue
        flags = cached_column_flags(base, np.asarray(idx, dtype=np.int64))  # the fit-entry inf check already scanned these columns of this frame matrix
        if flags is not None:
            out[np.asarray(js, dtype=np.int64)] = flags
            continue
        res = np.empty(len(js), dtype=np.bool_)
        with parallel_kernel_entry():
            (_finite_columns_rowmajor_at if major == "C" else _finite_columns_colmajor_at)(base, np.asarray(idx, dtype=np.int64), res)
        out[np.asarray(js, dtype=np.int64)] = res
    return out


@njit(cache=True, nogil=True, parallel=True)
def _put_columns_njit(dst: np.ndarray, cols: np.ndarray, src: np.ndarray) -> None:
    """``dst[:, cols] = src`` for row-major ``dst`` (n, K) and ``src`` (n, m): row tiles in parallel, every row of ``src`` read once and written within the same row of ``dst``."""
    n = src.shape[0]
    m = cols.shape[0]
    for bt in prange((n + 1023) // 1024):
        for i in range(bt * 1024, min(n, (bt + 1) * 1024)):
            for t in range(m):
                dst[i, cols[t]] = src[i, t]


def put_columns(dst: np.ndarray, cols: np.ndarray, src: np.ndarray) -> None:
    """``dst[:, cols] = src``, the same values: a slice assignment when ``cols`` is one run of consecutive columns, else the row-parallel scatter for C-contiguous arrays of one dtype, else numpy.

    numpy's advanced-index assignment along the columns writes element by element: 331 ms for 160 int8 columns of 100000 rows, against 3 ms for the slice, and the fused device binning wrote every
    block of codes that way (60 blocks, 14.6 s of a 100000 x 10000 fit)."""
    cols = np.asarray(cols, dtype=np.int64)
    if cols.size == 0:
        return
    c0 = int(cols[0])
    if cols.size == 1 or bool(np.all(np.diff(cols) == 1)):
        dst[:, c0 : c0 + int(cols.size)] = src
        return
    if dst.dtype == src.dtype and dst.ndim == 2 and src.ndim == 2 and dst.flags.c_contiguous and src.flags.c_contiguous and src.shape == (dst.shape[0], cols.size) and int(cols.min()) >= 0:
        with parallel_kernel_entry():  # the binning blocks run on a thread pool
            _put_columns_njit(dst, cols, src)
        return
    dst[:, cols] = src


#: Elements per task of :func:`_flat_has_nan_njit`.
_NAN_SCAN_CHUNK = 1 << 18


@njit(cache=True, nogil=True, parallel=True)
def _flat_has_nan_njit(v):
    """Whether the 1-D float array ``v`` holds a NaN: chunks of ``_NAN_SCAN_CHUNK`` on all cores, each stopping at its first NaN."""
    m = v.shape[0]
    chunks = (m + _NAN_SCAN_CHUNK - 1) // _NAN_SCAN_CHUNK
    hit = np.zeros(chunks, dtype=np.bool_)
    for c in prange(chunks):
        lo = c * _NAN_SCAN_CHUNK
        hi = min(m, lo + _NAN_SCAN_CHUNK)
        for i in range(lo, hi):
            x = v[i]
            if x != x:
                hit[c] = True
                break
    for c in range(chunks):
        if hit[c]:
            return True
    return False


def array_has_nan(arr: np.ndarray, tile_rows: int = 65536) -> bool:
    """Whether the float array ``arr`` holds a NaN, with no temporary of its size. A C- or F-contiguous float32 / double-precision array of at least ``_NAN_SCAN_CHUNK`` elements is read as its flat memory on
    all cores (a 100000 x 167 float32 block of a column-major code matrix: 10 ms for ``np.isnan`` of strided row tiles); another is read by ``np.isnan`` in row tiles. A non-float array has none."""
    if arr.dtype.kind != "f" or arr.size == 0:
        return False
    if arr.dtype in (np.float32, np.float64) and arr.size >= _NAN_SCAN_CHUNK and (arr.flags.c_contiguous or arr.flags.f_contiguous):  # Intentional float64: the two float widths the flat scan reads
        flat = arr.reshape(-1, order="C" if arr.flags.c_contiguous else "F")  # the memory in its own order: a view, no copy
        with parallel_kernel_entry():
            return bool(_flat_has_nan_njit(flat))
    for r0 in range(0, int(arr.shape[0]), tile_rows):
        if np.isnan(arr[r0 : r0 + tile_rows]).any():
            return True
    return False


@njit(cache=True, nogil=True)
def _column_rows_serial_njit(base, idx, out):
    """``out[j, i] = base[i, idx[j]]`` on the calling thread: the columns ``idx`` of the C-contiguous ``base`` as rows, in row tiles, each row of ``base`` read once across the picked columns (16
    near float32 columns share one or two cache lines a row). For tasks that already run on a pool, where the parallel transpose would serialise them on the parallel-kernel lock."""
    n = base.shape[0]
    w = out.shape[0]
    for r0 in range(0, n, _ROW_INNER_TILE):
        r1 = min(n, r0 + _ROW_INNER_TILE)
        for j in range(w):
            c = idx[j]
            for i in range(r0, r1):
                out[j, i] = base[i, c]


def column_run_rows(columns: "list[np.ndarray]") -> "np.ndarray | None":
    """The 1-D ``columns`` as the rows of one C-contiguous array, copied on the calling thread by :func:`_column_rows_serial_njit` when they are all columns of one C-contiguous matrix; ``None``
    otherwise."""
    if not columns:
        return None
    first = _column_in_matrix(columns[0])
    if first is None:
        return None
    base = first[0]
    idx = np.empty(len(columns), dtype=np.int64)
    idx[0] = first[1]
    for t, c in enumerate(columns[1:], 1):
        got = _column_in_matrix(c)
        if got is None or got[0] is not base:
            return None
        idx[t] = got[1]
    out = np.empty((len(columns), int(base.shape[0])), dtype=base.dtype)
    _column_rows_serial_njit(base, idx, out)
    return out
