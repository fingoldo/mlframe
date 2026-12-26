"""Host finiteness and NaN scans without an array-sized boolean temporary: per column of a 2-D array (:func:`finite_columns`), per 1-D column of a frame matrix grouped by the matrix it is a
view of (:func:`columns_all_finite`), any / all of a 1-D column (:func:`finite_any_all`) and any NaN of a float block (:func:`array_has_nan`). Re-exported by ``_fast_host_ops``."""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numba import njit, prange

from mlframe._numba_parallel_guard import parallel_kernel_entry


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


@njit(parallel=True, nogil=True, cache=True)
def _finite_columns_rowmajor_branchfree(X: np.ndarray, out: np.ndarray) -> None:
    """:func:`_finite_columns_rowmajor` with no branch a value: a block's flags are ANDed with ``x - x == 0`` (false for NaN and the infinities), so the row walk vectorises
    (1 GB of float32: 0.129 against 0.183 s). Not the default: :func:`_finite_columns_rowblocks` is 3.6 times faster at 100000 x 10000."""
    n, k = X.shape
    block = 64
    for b in prange((k + block - 1) // block):
        j0 = b * block
        w = min(k, j0 + block) - j0
        ok = np.ones(w, dtype=np.bool_)
        for i in range(n):
            for j in range(w):
                x = X[i, j0 + j]
                ok[j] &= (x - x) == 0.0
        for j in range(w):
            out[j0 + j] = ok[j]


@njit(parallel=True, nogil=True, cache=True)
def _finite_columns_rowmajor_at_branchfree(base: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
    """:func:`_finite_columns_rowmajor_at` with no branch a value (the flags ANDed as in :func:`_finite_columns_rowmajor_branchfree`). Not the default: :func:`_finite_columns_rowblocks_at`."""
    n = base.shape[0]
    k = idx.shape[0]
    block = 64
    for b in prange((k + block - 1) // block):
        j0 = b * block
        w = min(k, j0 + block) - j0
        ok = np.ones(w, dtype=np.bool_)
        cols = idx[j0 : j0 + w]
        for i in range(n):
            for j in range(w):
                x = base[i, cols[j]]
                ok[j] &= (x - x) == 0.0
        for j in range(w):
            out[j0 + j] = ok[j]


#: Bytes of the per-row-block flag rows of :func:`_finite_columns_rowblocks` (blocks are fewer when the columns are many).
_ROWBLOCK_FLAG_BYTES = 1 << 24


def _rowblock_count(n: int, k: int) -> int:
    """Row blocks of the row-block scans: four a thread, at most one a row and at most :data:`_ROWBLOCK_FLAG_BYTES` of flags. Python, not compiled: a kernel that reads the thread count
    cannot be cached by numba, and every process compiled the scans again."""
    return int(max(1, min(n, numba.get_num_threads() * 4, _ROWBLOCK_FLAG_BYTES // max(k, 1))))


@njit(parallel=True, nogil=True, cache=True)
def _merge_rowblock_flags(flags: np.ndarray, out: np.ndarray) -> None:
    """``out[j]``: column ``j`` is finite in every row block (columns in parallel, each stopping at its first block with a non-finite value)."""
    nb, k = flags.shape
    for j in prange(k):
        ok = True
        for b in range(nb):
            if flags[b, j] == 0:
                ok = False
                break
        out[j] = ok


@njit(parallel=True, nogil=True, cache=True)
def _finite_columns_rowblocks(X: np.ndarray, lo: int, hi: int, nb: int, out: np.ndarray) -> None:
    """``out[j]``: every row of column ``lo + j`` of the row-major ``X`` is finite. Row blocks in parallel, each ANDing its own flag row with ``x - x == 0`` (false for NaN and the infinities)
    over whole contiguous row runs, so the inner loop vectorises and every thread streams its own rows: 4 GB of float32 in 0.141 s, against 0.663 s for the column-block
    :func:`_finite_columns_rowmajor_at_branchfree` (its threads walk all the rows, a 256-byte piece of each)."""
    n = X.shape[0]
    k = hi - lo
    flags = np.ones((nb, k), dtype=np.uint8)
    for b in prange(nb):
        f = flags[b]
        for i in range(b * n // nb, (b + 1) * n // nb):
            row = X[i, lo:hi]
            for j in range(k):
                x = row[j]
                f[j] &= np.uint8((x - x) == 0.0)
    _merge_rowblock_flags(flags, out)


@njit(parallel=True, nogil=True, cache=True)
def _finite_columns_rowblocks_at(base: np.ndarray, idx: np.ndarray, nb: int, out: np.ndarray) -> None:
    """``out[j]``: every row of column ``idx[j]`` of the row-major ``base`` is finite (row blocks as in :func:`_finite_columns_rowblocks`, the picked values of a row gathered; 4 GB in 0.307
    s against 0.663 s)."""
    n = base.shape[0]
    k = idx.shape[0]
    flags = np.ones((nb, k), dtype=np.uint8)
    for b in prange(nb):
        f = flags[b]
        for i in range(b * n // nb, (b + 1) * n // nb):
            row = base[i]
            for j in range(k):
                x = row[idx[j]]
                f[j] &= np.uint8((x - x) == 0.0)
    _merge_rowblock_flags(flags, out)


def _contiguous_run(idx: np.ndarray) -> "tuple[int, int] | None":
    """``(lo, hi)`` when ``idx`` is ``lo, lo + 1, ..., hi - 1``, else ``None``."""
    if idx.size == 0:
        return None
    lo = int(idx[0])
    hi = lo + int(idx.size)
    return (lo, hi) if int(idx[-1]) == hi - 1 and bool((np.diff(idx) == 1).all()) else None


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
    with parallel_kernel_entry():  # reached from the scorer threads of the bootstrap pool
        if A.flags.f_contiguous or not A.flags.c_contiguous:
            _finite_columns_colmajor(A, out)
        else:
            _finite_columns_rowblocks(A, 0, A.shape[1], _rowblock_count(A.shape[0], A.shape[1]), out)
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
    from ._fast_host_ops import _column_in_matrix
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
        pick = np.asarray(idx, dtype=np.int64)
        run = _contiguous_run(pick) if major == "C" else None
        with parallel_kernel_entry():
            if run is not None:
                _finite_columns_rowblocks(base, run[0], run[1], _rowblock_count(base.shape[0], len(pick)), res)
            elif major == "C":
                _finite_columns_rowblocks_at(base, pick, _rowblock_count(base.shape[0], len(pick)), res)
            else:
                _finite_columns_colmajor_at(base, pick, res)
        out[np.asarray(js, dtype=np.int64)] = res
    return out


#: Elements per task of :func:`_flat_has_nan_njit`.
_NAN_SCAN_CHUNK = 1 << 18
#: Elements of one vectorised run inside a chunk (a chunk stops at the first run holding a NaN).
_NAN_SCAN_RUN = 4096


@njit(cache=True, nogil=True, parallel=True)
def _flat_has_nan_njit(v):
    """Whether the 1-D float array ``v`` holds a NaN: chunks of ``_NAN_SCAN_CHUNK`` on all cores, each stopping at its first NaN."""
    m = v.shape[0]
    chunks = (m + _NAN_SCAN_CHUNK - 1) // _NAN_SCAN_CHUNK
    hit = np.zeros(chunks, dtype=np.bool_)
    for c in prange(chunks):
        lo = c * _NAN_SCAN_CHUNK
        hi = min(m, lo + _NAN_SCAN_CHUNK)
        # an OR over runs of _NAN_SCAN_RUN elements with no exit inside a run: the loop vectorises (a break per element kept it scalar; 3.5 -> 2.9 ms a 100000 x 167 float32 block)
        for s in range(lo, hi, _NAN_SCAN_RUN):
            acc = False
            for i in range(s, min(hi, s + _NAN_SCAN_RUN)):
                acc |= v[i] != v[i]
            if acc:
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
