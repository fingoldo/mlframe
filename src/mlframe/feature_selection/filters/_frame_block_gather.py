"""Picked rows of named columns of a pandas frame, gathered from the frame's numpy blocks.

The stages that sample rows of many columns (the dominant-candidate screen, the candidate pre-screen, the linear-fit gate) resolved every column on its own: a lookup in the frame, a view, and
an address read to find the frame matrix it belongs to (0.2 to 0.3 s at 10000 columns, about 6 us a column), then a parallel gather per matrix. Here the names are mapped to the frame's blocks
once per call and each block is gathered in one parallel pass: a block whose rows are runs of a C-contiguous matrix (a frame built from a 2-D array) a picked row at a time across its columns, a
block of contiguous columns (pandas' own block, a frame built from a dict or an F-ordered array) a column at a time. ``None`` sends the caller to its per-column path (no pandas frame, repeated
names, a name outside the numpy blocks such as an extension or a lazily engineered column, a block that is not numeric)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numba import njit, prange

from mlframe._numba_parallel_guard import parallel_kernel_entry

#: picked rows of one tile of the column-major gathers (a tile of a column is 4 KB of float32 read and written once)
_ROW_TILE = 1024


@njit(parallel=True, nogil=True, cache=True)
def _gather_row_run_into(base: np.ndarray, rows: np.ndarray, c0: int, d0: int, k: int, out: np.ndarray) -> None:
    """``out[i, d0 : d0 + k] = base[rows[i], c0 : c0 + k]``: a run of neighbouring columns of the C-contiguous ``base`` into a run of ``out``, each picked row one contiguous copy (the
    indexed gather of ``_gather_rows_columns_into`` read and wrote an element at a time through its index arrays, 3 GB/s at 30000 rows of 10000 columns)."""
    for i in prange(rows.shape[0]):
        src = base[rows[i], c0 : c0 + k]
        dst = out[i, d0 : d0 + k]
        for j in range(k):
            dst[j] = src[j]


@njit(parallel=True, nogil=True, cache=True)
def _gather_colmajor_rows_into(MT: np.ndarray, rows: np.ndarray, idx: np.ndarray, dest: np.ndarray, out: np.ndarray) -> None:
    """``out[i, dest[j]] = MT[idx[j], rows[i]]`` for the C-contiguous ``(k, n)`` transpose ``MT`` of a block of contiguous columns: tiles of picked rows in parallel, each tile read down one
    column at a time (the reads of a column are increasing positions of one contiguous row of ``MT``)."""
    m = rows.shape[0]
    k = idx.shape[0]
    for bt in prange((m + _ROW_TILE - 1) // _ROW_TILE):
        r0 = bt * _ROW_TILE
        r1 = min(m, r0 + _ROW_TILE)
        for j in range(k):
            src = MT[idx[j]]
            d = dest[j]
            for i in range(r0, r1):
                out[i, d] = src[rows[i]]


@njit(parallel=True, nogil=True, cache=True)
def _gather_colmajor_columns_into(MT: np.ndarray, rows: np.ndarray, idx: np.ndarray, dest: np.ndarray, out: np.ndarray) -> None:
    """``out[dest[j], i] = MT[idx[j], rows[i]]``: the picked rows of each column of a block of contiguous columns written as one contiguous row of ``out``, the columns in parallel."""
    m = rows.shape[0]
    for j in prange(idx.shape[0]):
        src = MT[idx[j]]
        dst = out[dest[j]]
        for i in range(m):
            dst[i] = src[rows[i]]


def _frame_block_members(X: Any, names: Sequence[Any]) -> "list | None":
    """``[(M, q, dest), ...]``: for each numpy block ``M`` (``(n, k)`` view of ``fe_numpy_blocks``) holding some of ``names``, the block columns ``q`` and the positions ``dest`` in
    ``names`` they fill (int64 arrays). ``None`` when ``X`` is no pandas frame with unique names and readable blocks, or a name is not in a numpy block."""
    from ._fe_frame_ops import fe_numpy_blocks

    columns = getattr(X, "columns", None)
    if columns is None or not getattr(columns, "is_unique", False):
        return None
    blocks = fe_numpy_blocks(X)
    if blocks is None:
        return None
    where = np.full(len(columns), -1, dtype=np.int64)  # frame position -> block number
    inner = np.zeros(len(columns), dtype=np.int64)  # frame position -> column of its block
    for b, (locs, _M) in enumerate(blocks):
        where[locs] = b
        inner[locs] = np.arange(len(locs), dtype=np.int64)
    try:
        pos = np.asarray(columns.get_indexer(list(names)), dtype=np.int64)
    except (TypeError, ValueError):  # best-effort: names the index cannot look up go the per-column way
        return None
    if pos.size == 0 or bool((pos < 0).any()):
        return None
    blk = where[pos]
    if bool((blk < 0).any()):
        return None
    out = []
    for b in np.unique(blk).tolist():
        dest = np.flatnonzero(blk == b).astype(np.int64)
        out.append((blocks[b][1], inner[pos[dest]], dest))
    return out


def _is_run(a: np.ndarray) -> bool:
    """Whether the int64 positions ``a`` are consecutive increasing integers."""
    return a.shape[0] > 0 and int(a[-1]) - int(a[0]) == a.shape[0] - 1 and bool((np.diff(a) == 1).all())


def _row_runs_owner(M: np.ndarray) -> "tuple[np.ndarray, int] | None":
    """``(base, first column)`` when the block ``M`` is a run of columns of the C-contiguous ``(n, K)`` matrix ``base``, else ``None``."""
    from ._fast_host_ops import _column_in_matrix

    if M.shape[1] == 0 or M.strides[1] != M.itemsize or M.strides[0] == M.itemsize:
        return None
    return _column_in_matrix(M[:, 0])


def frame_rows_at(X: Any, names: Sequence[Any], rows: Any, dtype: Any, transposed: bool = False, out: "np.ndarray | None" = None) -> "np.ndarray | None":
    """The rows ``rows`` of the columns ``names`` of the pandas frame ``X`` as a C-contiguous array of ``dtype``: ``(len(rows), k)`` (``columns_at_rows``), or ``(k, len(rows))`` with
    ``transposed`` (``rows_of_columns_at``); the same values as those. ``None`` when the frame cannot be read by its blocks (see the module docstring). A row out of range raises
    ``IndexError``. ``out``, a C-contiguous array of that shape and dtype, is filled and returned instead of a new one (a caller gathering block after block reuses its pages: a
    fresh 67 MB block per call cost a third of the gather in page faults)."""
    from ._fast_host_ops import _gather_rows_columns_into, _gather_rows_of_columns_inner

    members = _frame_block_members(X, names)
    if members is None or any(M.dtype.kind not in "biuf" for M, _q, _d in members):  # an object or datetime block keeps the caller's conversion and its errors
        return None
    dt = np.dtype(dtype)
    pick = np.ascontiguousarray(rows, dtype=np.int64)
    n = len(X)
    if pick.size and (int(pick.min()) < 0 or int(pick.max()) >= n):
        raise IndexError(f"row index out of range for {n} rows")
    shape = (len(names), pick.shape[0]) if transposed else (pick.shape[0], len(names))
    if out is None or out.shape != shape or out.dtype != dt or not out.flags.c_contiguous:
        out = np.empty(shape, dtype=dt)
    for M, q, dest in members:
        if M.dtype == dt:
            owner = _row_runs_owner(M)
            if owner is not None:
                base, j0 = owner
                with parallel_kernel_entry():
                    if transposed:
                        _gather_rows_of_columns_inner(base, q + j0, dest, pick, out)
                    elif _is_run(q) and _is_run(dest):  # names in frame order: a contiguous copy per picked row
                        _gather_row_run_into(base, pick, int(q[0]) + j0, int(dest[0]), int(q.shape[0]), out)
                    else:
                        _gather_rows_columns_into(base, pick, q + j0, dest, out)
                continue
            if M.strides[0] == M.itemsize:  # contiguous columns: the block's transpose is C-contiguous
                with parallel_kernel_entry():
                    (_gather_colmajor_columns_into if transposed else _gather_colmajor_rows_into)(M.T, pick, q, dest, out)
                continue
        for qq, d in zip(q.tolist(), dest.tolist()):  # another dtype or layout: one column at a time, cast after the pick
            vals = np.asarray(M[:, qq][pick], dtype=dt)
            if transposed:
                out[d] = vals
            else:
                out[:, d] = vals
    return out
