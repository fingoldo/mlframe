"""The streamed collinearity pass of the degenerate-column audit (:func:`_collinear_hits_streaming`): random projections of every zero-mean unit column, a sorted-window
candidate search, and an exact correlation confirmation of each candidate pair, batched over the frame matrix or the rows of a block when the columns are views of one.
Memory is a few vectors of length ``n_rows``. Re-exported by ``_mrmr_degenerate``."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from numba import njit, prange

from ._fe_usability_signal import _crit_np_dtype

# the audit's own logger: its records keep the name they had before the pass moved here
logger = logging.getLogger("mlframe.feature_selection.filters._mrmr_degenerate")

# Perfect-collinearity tolerance. |Pearson| within this of 1.0 counts as a perfect
# linear dependence (covers float round-off in an exact 2*x+3 relationship).
_COLLINEAR_TOL = 1e-9


def _column_values(X, name):
    """One column of ``X`` as an ndarray, by the label ``_column_arrays`` yielded for it."""
    if isinstance(X, pd.DataFrame):
        from ._fe_frame_ops import fe_column_values

        return fe_column_values(X, name)
    if hasattr(X, "get_column") and not isinstance(X, np.ndarray):
        return X.get_column(name).to_numpy()
    return np.asarray(X)[:, name]


#: Unit columns kept by the collinearity confirmation: at most this many, and at most this many bytes together.
_UNIT_CACHE_MAX_COLUMNS = 128
_UNIT_CACHE_BYTES = 256 * 1024 * 1024


def _unit_column(X: Any, name: Any) -> "np.ndarray | None":
    """The column as a zero-mean unit-norm vector at the crit dtype (non-finite values replaced by the column mean, as the Gram path does), or ``None`` for a zero-variance column."""
    # one contiguous copy first: every pass below over a strided column of a frame matrix costs a cache line an element (17.8 ms for 500000 rows against 2.3 ms on a contiguous one, 9 ms with the copy)
    v = np.ascontiguousarray(np.asarray(_column_values(X, name), dtype=_crit_np_dtype()))
    fin = np.isfinite(v)
    if not fin.all():
        v = np.where(fin, v, float(v[fin].mean()) if fin.any() else 0.0)
    v = v - v.mean()
    norm = float(np.sqrt(v @ v))
    return v / norm if norm > 0 else None


#: Random projections of every unit column in the streamed collinearity pass (see :func:`_collinear_hits_streaming`).
_STREAM_PROJECTIONS = 8

#: Bytes of columns stacked for one parallel pass of the unit projections.
_UNIT_PROJECTION_BLOCK_BYTES = 32 << 20


@njit(cache=True, nogil=True, parallel=True)
def _unit_projections_njit(block, basis, good, proj):
    """For each row ``j`` of ``block`` (one column of the data): whether it has variance (``good[j]``) and the projections ``proj[j]`` of its unit vector on the three columns of ``basis``.

    The unit vector is :func:`_unit_column`'s: non-finite values replaced by the mean of the finite ones, centred, divided by the norm; two passes over the column and no temporary (the numpy chain made
    six passes and as many 2 MB arrays per column, 8.3 s for 1000 columns of 500000 rows)."""
    m, n = block.shape
    for j in prange(m):
        total = 0.0
        count = 0
        for i in range(n):
            x = float(block[j, i])  # the sums of a column are accumulated in double whatever the data dtype: under numba float() keeps a float32, but it only ever meets the double accumulators, which widen it exactly
            if np.isfinite(x):
                total += x
                count += 1
        mean = total / count if count > 0 else 0.0
        ss = 0.0
        p0 = 0.0
        p1 = 0.0
        p2 = 0.0
        for i in range(n):
            x = float(block[j, i])  # the centred sums and the projections are accumulated in double: the float32 value only ever meets double operands, which widen it exactly
            d = (x - mean) if np.isfinite(x) else 0.0
            ss += d * d
            p0 += d * basis[i, 0]
            p1 += d * basis[i, 1]
            p2 += d * basis[i, 2]
        norm = np.sqrt(ss)
        good[j] = norm > 0.0
        if norm > 0.0:
            proj[j, 0] = p0 / norm
            proj[j, 1] = p1 / norm
            proj[j, 2] = p2 / norm
        else:
            proj[j, 0] = 0.0
            proj[j, 1] = 0.0
            proj[j, 2] = 0.0


@njit(cache=True, nogil=True, parallel=True)
def _unit_projections_matrix_njit(base, idx, basis, good, proj, width):
    """:func:`_unit_projections_njit` of the columns ``idx`` of the row-major matrix ``base`` read in place, ``width`` neighbouring columns per task: each column's sums run over the rows in order
    with the same operations, so ``good`` and ``proj`` (row ``t`` for column ``idx[t]``) are that kernel's bits without the transposed copy of the columns. A task walks every row of the matrix twice,
    and a row of a wide matrix is a page of its own, so the wider the task the fewer page walks per column: at 100000 x 2000 the transposed blocks took 0.58 s, 16 columns a task 0.67 s, 256 0.30 s."""
    n = base.shape[0]
    m = idx.shape[0]
    for b in prange((m + width - 1) // width):
        j0 = b * width
        w = min(width, m - j0)
        total = np.zeros(width)
        count = np.zeros(width, dtype=np.int64)
        for i in range(n):
            for t in range(w):
                x = float(base[i, idx[j0 + t]])
                if np.isfinite(x):
                    total[t] += x
                    count[t] += 1
        mean = np.zeros(width)
        for t in range(w):
            mean[t] = total[t] / count[t] if count[t] > 0 else 0.0
        ss = np.zeros(width)
        p0 = np.zeros(width)
        p1 = np.zeros(width)
        p2 = np.zeros(width)
        for i in range(n):
            b0 = basis[i, 0]
            b1 = basis[i, 1]
            b2 = basis[i, 2]
            for t in range(w):
                x = float(base[i, idx[j0 + t]])
                d = (x - mean[t]) if np.isfinite(x) else 0.0
                ss[t] += d * d
                p0[t] += d * b0
                p1[t] += d * b1
                p2[t] += d * b2
        for t in range(w):
            j = j0 + t
            norm = np.sqrt(ss[t])
            good[j] = norm > 0.0
            if norm > 0.0:
                proj[j, 0] = p0[t] / norm
                proj[j, 1] = p1[t] / norm
                proj[j, 2] = p2[t] / norm
            else:
                proj[j, 0] = 0.0
                proj[j, 1] = 0.0
                proj[j, 2] = 0.0


@njit(cache=True, nogil=True, parallel=True)
def _unit_projections_q_njit(block, basis, good, proj):
    """:func:`_unit_projections_njit` on all ``q = basis.shape[1]`` columns of ``basis``: the same unit vector and the same double sums, ``q`` projections instead of three."""
    m, n = block.shape
    q = basis.shape[1]
    for j in prange(m):
        total = 0.0
        count = 0
        for i in range(n):
            x = float(block[j, i])
            if np.isfinite(x):
                total += x
                count += 1
        mean = total / count if count > 0 else 0.0
        ss = 0.0
        acc = np.zeros(q)
        for i in range(n):
            x = float(block[j, i])
            d = (x - mean) if np.isfinite(x) else 0.0
            ss += d * d
            for r in range(q):
                acc[r] += d * basis[i, r]
        norm = np.sqrt(ss)
        good[j] = norm > 0.0
        for r in range(q):
            proj[j, r] = acc[r] / norm if norm > 0.0 else 0.0


@njit(cache=True, nogil=True, parallel=True)
def _unit_projections_matrix_q_njit(base, idx, basis, good, proj, width):
    """:func:`_unit_projections_matrix_njit` on all ``q = basis.shape[1]`` columns of ``basis`` (the columns ``idx`` of the row-major ``base`` read in place, ``width`` per task)."""
    n = base.shape[0]
    m = idx.shape[0]
    q = basis.shape[1]
    for b in prange((m + width - 1) // width):
        j0 = b * width
        w = min(width, m - j0)
        total = np.zeros(width)
        count = np.zeros(width, dtype=np.int64)
        for i in range(n):
            for t in range(w):
                x = float(base[i, idx[j0 + t]])
                if np.isfinite(x):
                    total[t] += x
                    count[t] += 1
        mean = np.zeros(width)
        for t in range(w):
            mean[t] = total[t] / count[t] if count[t] > 0 else 0.0
        ss = np.zeros(width)
        acc = np.zeros((width, q))
        for i in range(n):
            for t in range(w):
                x = float(base[i, idx[j0 + t]])
                d = (x - mean[t]) if np.isfinite(x) else 0.0
                ss[t] += d * d
                for r in range(q):
                    acc[t, r] += d * basis[i, r]
        for t in range(w):
            j = j0 + t
            norm = np.sqrt(ss[t])
            good[j] = norm > 0.0
            for r in range(q):
                proj[j, r] = acc[t, r] / norm if norm > 0.0 else 0.0


@njit(cache=True, nogil=True, inline="always")
def _projections_agree(proj, a, b, window):
    """Whether the projections of columns ``a`` and ``b`` all agree within ``window`` up to one common sign, read from the first projection (both signs tried when either first projection
    is within ``window`` of zero)."""
    pa0 = proj[a, 0]
    pb0 = proj[b, 0]
    ambiguous = min(abs(pa0), abs(pb0)) <= window
    prod = pa0 * pb0
    if ambiguous or prod >= 0.0:
        same = True
        for r in range(proj.shape[1]):
            if abs(proj[a, r] - proj[b, r]) > window:
                same = False
                break
        if same:
            return True
    if ambiguous or prod <= 0.0:
        for r in range(proj.shape[1]):
            if abs(proj[a, r] + proj[b, r]) > window:
                return False
        return True
    return False


@njit(cache=True, nogil=True)
def _projection_candidates_njit(order, proj, window):
    """``(a, b)`` with ``a < b``: the pairs of columns (``order`` sorted by ``|proj[:, 0]|``) whose projections all agree within ``window``, up to one common sign. The sign is read from the first
    projection; where either first projection is within ``window`` of zero both signs are tried. Counted, then filled."""
    m = order.shape[0]
    mag = np.abs(proj[order, 0])
    total = 0
    for phase in range(2):
        if phase == 1:
            ca = np.empty(total, dtype=np.int64)
            cb = np.empty(total, dtype=np.int64)
            total = 0
        hi = 0
        for pos in range(m):
            a = order[pos]
            if hi < pos + 1:
                hi = pos + 1
            while hi < m and mag[hi] <= mag[pos] + window:
                hi += 1
            for t in range(pos + 1, hi):
                b = order[t]
                if _projections_agree(proj, a, b, window):
                    if phase == 1:
                        ca[total] = min(a, b)
                        cb[total] = max(a, b)
                    total += 1
    return ca, cb


def _projection_task_width(n_columns: int) -> int:
    """Columns per task of :func:`_unit_projections_matrix_njit`: the widest multiple of 16 up to 256 that still gives every numba thread two tasks."""
    import numba

    per = int(n_columns) // max(1, 2 * int(numba.get_num_threads()))
    return int(min(256, max(16, per // 16 * 16)))


def _unit_projections(X: Any, live: list, basis: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """``(good, proj)``: which of the ``live`` columns have variance and the projections of their unit vectors on the three columns of ``basis``, a block of columns at a time on every core."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    dtype = _crit_np_dtype()
    n_rows = int(basis.shape[0])
    good = np.zeros(len(live), dtype=bool)
    q = int(basis.shape[1])
    proj = np.zeros((len(live), q), dtype=dtype)
    from ._fast_host_ops import _column_in_matrix

    # columns that are views of a C-contiguous frame matrix of the working dtype are projected in place, one parallel pass per matrix; the rest go a transposed block at a time
    groups: dict = {}
    rest: list = []
    for pos, name in enumerate(live):
        vals = np.asarray(_column_values(X, name))
        w = _column_in_matrix(vals) if vals.ndim == 1 and vals.dtype == dtype else None
        if w is None:
            rest.append(pos)
        else:
            groups.setdefault(id(w[0]), (w[0], [], []))
            groups[id(w[0])][1].append(pos)
            groups[id(w[0])][2].append(w[1])
    for base, positions, idx in groups.values():
        g = np.zeros(len(positions), dtype=bool)
        pr = np.zeros((len(positions), q), dtype=np.float64)  # Intentional float64: the projections are accumulated and kept in double, as the matrix product with the double basis was
        with parallel_kernel_entry():
            # the unrolled three-projection kernel for three, the general one otherwise (the streamed pass takes _STREAM_PROJECTIONS)
            (_unit_projections_matrix_njit if q == 3 else _unit_projections_matrix_q_njit)(base, np.asarray(idx, dtype=np.int64), basis, g, pr, _projection_task_width(len(idx)))
        good[positions] = g
        proj[positions] = pr
    step = max(1, min(64, _UNIT_PROJECTION_BLOCK_BYTES // max(1, n_rows * np.dtype(dtype).itemsize)))
    for r0 in range(0, len(rest), step):
        positions = rest[r0 : r0 + step]
        names = [live[q] for q in positions]
        # the block's rows are the columns: a strided column of a frame matrix is copied by the tiled transpose (``rows_of_columns``), not gathered one at a time (10 s of 13 at 500000 x 1000)
        from ._fast_host_ops import rows_of_columns

        block = rows_of_columns([np.asarray(_column_values(X, name)) for name in names])
        if block.dtype != dtype:
            block = block.astype(dtype)
        g = np.zeros(len(names), dtype=bool)
        pr = np.zeros((len(names), q), dtype=np.float64)  # Intentional float64: the projections are accumulated and kept in double, as the matrix product with the double basis was
        with parallel_kernel_entry():
            (_unit_projections_njit if q == 3 else _unit_projections_q_njit)(block, basis, g, pr)
        good[positions] = g
        proj[positions] = pr
    return good, proj


@njit(cache=True, nogil=True, parallel=True)
def _candidate_corrs_njit(base, cols, pa, pb, out):
    """``out[p]`` = the Pearson correlation of the columns ``cols[pa[p]]`` and ``cols[pb[p]]`` of the row-major matrix ``base``, every needed column read once per row block.

    The unit column is :func:`_unit_column`'s: non-finite values count as the mean of the finite ones (zero after centring), the sums are accumulated in double, the mean comes from a first pass and the
    centred sums from a second, so the value is the two-pass dot product of two unit vectors. The rows are cut in blocks over the threads; a block keeps its partial sums, added in a fixed order.
    """
    n = base.shape[0]
    m = cols.shape[0]
    npair = pa.shape[0]
    nb = (n + 2047) // 2048
    tot = np.zeros((nb, m))
    cnt = np.zeros((nb, m))
    for b in prange(nb):
        for i in range(b * 2048, min(n, b * 2048 + 2048)):
            for c in range(m):
                x = float(base[i, cols[c]])
                if np.isfinite(x):
                    tot[b, c] += x
                    cnt[b, c] += 1.0
    mean = np.zeros(m)
    for c in range(m):
        t = 0.0
        k = 0.0
        for b in range(nb):
            t += tot[b, c]
            k += cnt[b, c]
        mean[c] = t / k if k > 0.0 else 0.0
    ssb = np.zeros((nb, m))
    dotb = np.zeros((nb, npair))
    for b in prange(nb):
        d = np.zeros(m)
        for i in range(b * 2048, min(n, b * 2048 + 2048)):
            for c in range(m):
                x = float(base[i, cols[c]])
                if np.isfinite(x):
                    d[c] = x - mean[c]
                else:
                    d[c] = 0.0
                ssb[b, c] += d[c] * d[c]
            for p in range(npair):
                dotb[b, p] += d[pa[p]] * d[pb[p]]
    for p in range(npair):
        ssa = 0.0
        ssc = 0.0
        dot = 0.0
        for b in range(nb):
            ssa += ssb[b, pa[p]]
            ssc += ssb[b, pb[p]]
            dot += dotb[b, p]
        den = np.sqrt(ssa) * np.sqrt(ssc)
        out[p] = dot / den if den > 0.0 else 0.0


@njit(cache=True, nogil=True, parallel=True)
def _candidate_corrs_rows_njit(block, rows, pa, pb, out):
    """``out[p]`` = the Pearson correlation of the rows ``rows[pa[p]]`` and ``rows[pb[p]]`` of the C-contiguous ``(K, n)`` block ``block`` (each row one column of the data, as a pandas block keeps them).

    The unit column is :func:`_unit_column`'s: non-finite values count as the mean of the finite ones, sums in double, the mean from a first pass and the centred sums from a second. Every needed row's
    mean and norm come from one parallel pass, then every pair's centred dot product from another."""
    m = rows.shape[0]
    n = block.shape[1]
    mean = np.zeros(m)
    norm = np.zeros(m)
    for c in prange(m):
        r = rows[c]
        t = 0.0
        k = 0
        for i in range(n):
            x = float(block[r, i])
            if np.isfinite(x):
                t += x
                k += 1
        mu = t / k if k > 0 else 0.0
        ss = 0.0
        for i in range(n):
            x = float(block[r, i])
            d = (x - mu) if np.isfinite(x) else 0.0
            ss += d * d
        mean[c] = mu
        norm[c] = np.sqrt(ss)
    for p in prange(pa.shape[0]):
        a = rows[pa[p]]
        b = rows[pb[p]]
        ma = mean[pa[p]]
        mb = mean[pb[p]]
        dot = 0.0
        for i in range(n):
            x = float(block[a, i])
            y = float(block[b, i])
            dx = (x - ma) if np.isfinite(x) else 0.0
            dy = (y - mb) if np.isfinite(y) else 0.0
            dot += dx * dy
        den = norm[pa[p]] * norm[pb[p]]
        out[p] = dot / den if den > 0.0 else 0.0


def _row_in_block(c: np.ndarray) -> "tuple[np.ndarray, int] | None":
    """``(block, row index)`` when the 1-D contiguous ``c`` is one row of a C-contiguous ``(K, n)`` float block, or one column of an F-contiguous ``(n, K)`` matrix (whose transpose is that block;
    how a pandas frame built from a 2-D array keeps the columns of one dtype), else ``None``."""
    base = c.base
    if not (isinstance(base, np.ndarray) and base.ndim == 2 and c.ndim == 1 and c.flags.c_contiguous and base.dtype == c.dtype):
        return None
    if base.flags.f_contiguous and not base.flags.c_contiguous and base.shape[0] == c.shape[0]:
        base = base.T
    if not (base.flags.c_contiguous and base.shape[1] == c.shape[0]):
        return None
    off = c.__array_interface__["data"][0] - base.__array_interface__["data"][0]
    row = base.strides[0]
    if off < 0 or off % row or off // row >= base.shape[0]:
        return None
    return base, off // row


def _same_memory(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two blocks are the same memory with the same layout (each column's ``base.T`` is a fresh view object of one matrix)."""
    return a.__array_interface__["data"][0] == b.__array_interface__["data"][0] and a.shape == b.shape and a.strides == b.strides


def _candidate_corrs_rows(X: Any, live: list, candidates: "list[tuple[int, int]]") -> "np.ndarray | None":
    """:func:`_candidate_corrs_batch` for columns that are rows of ONE ``(K, n)`` block; ``nan`` for a pair outside it, ``None`` when no pair is inside."""
    where: dict = {}
    base = None
    for k in sorted({k for pair in candidates for k in pair}):
        try:
            w = _row_in_block(np.asarray(_column_values(X, live[k])))
        except Exception as exc:  # a column that cannot be read as an array: one by one
            logger.debug("degenerate audit: column %r cannot be read as an array (%s: %s)", live[k], type(exc).__name__, exc)
            continue
        if w is None or w[0].dtype.kind != "f" or (base is not None and not _same_memory(w[0], base)):
            continue
        base = w[0]
        where[k] = w[1]
    ok = [p for p, (a, b) in enumerate(candidates) if a in where and b in where]
    if not ok:
        return None
    need = sorted(where)
    pos = {k: c for c, k in enumerate(need)}
    rows = np.asarray([where[k] for k in need], dtype=np.int64)
    pa = np.asarray([pos[candidates[p][0]] for p in ok], dtype=np.int64)
    pb = np.asarray([pos[candidates[p][1]] for p in ok], dtype=np.int64)
    got = np.empty(len(ok), dtype=np.float64)  # Intentional float64: the correlations are summed and kept in double
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    with parallel_kernel_entry():
        _candidate_corrs_rows_njit(base, rows, pa, pb, got)
    out = np.full(len(candidates), np.nan)  # Intentional float64: the correlations are kept in double
    out[np.asarray(ok, dtype=np.int64)] = got
    return out


def _candidate_corrs_batch(X: Any, live: list, candidates: "list[tuple[int, int]]") -> "np.ndarray | None":
    """The correlation of every candidate pair (indices into ``live``) whose two columns are views of ONE row-major float matrix (a frame built from a 2-D array), from one row-blocked pass over that
    matrix; ``nan`` for a pair with another kind of column, and ``None`` when no pair can be done this way (the caller confirms those one by one). A unit column per candidate rebuilt from a strided
    frame column cost 11 ms each (1612 of them, 18 s of the audit at 500000 x 1000)."""
    from ._fast_host_ops import _column_in_matrix

    if not candidates or not hasattr(X, "columns"):
        return None
    where: dict = {}
    base = None
    unreadable: list = []
    for k in sorted({k for pair in candidates for k in pair}):
        try:
            w = _column_in_matrix(np.asarray(_column_values(X, live[k])))
        except Exception as exc:  # a column that cannot be read as an array: one by one
            logger.debug("degenerate audit: column %r cannot be read as an array (%s: %s)", live[k], type(exc).__name__, exc)
            unreadable.append(k)
            continue
        if w is None or w[0].dtype.kind != "f" or (base is not None and w[0] is not base):
            continue
        base = w[0]
        where[k] = w[1]
    if unreadable:
        logger.warning("degenerate audit: %d candidate column(s) could not be read as an array and are confirmed one by one (slower path)", len(unreadable))
    ok = [p for p, (a, b) in enumerate(candidates) if a in where and b in where]
    if not ok:
        return None
    need = sorted(where)
    pos = {k: c for c, k in enumerate(need)}
    cols = np.asarray([where[k] for k in need], dtype=np.int64)
    pa = np.asarray([pos[candidates[p][0]] for p in ok], dtype=np.int64)
    pb = np.asarray([pos[candidates[p][1]] for p in ok], dtype=np.int64)
    got = np.empty(len(ok), dtype=np.float64)  # Intentional float64: the correlations are summed and kept in double
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    with parallel_kernel_entry():
        _candidate_corrs_njit(base, cols, pa, pb, got)
    out = np.full(len(candidates), np.nan)  # Intentional float64: the correlations are kept in double
    out[np.asarray(ok, dtype=np.int64)] = got
    return out


def _collinear_hits_streaming(X: Any, live: list, n_rows: int, tol: float = _COLLINEAR_TOL) -> "tuple[np.ndarray, dict]":
    """``(good, hits)``: which of the ``live`` columns have variance, and for each column ``j`` the earlier columns ``i`` with ``| |corr| - 1 | <= tol``.

    Memory is a few vectors of length ``n_rows``. ``_STREAM_PROJECTIONS`` Gaussian projections of every unit column give a signature that two columns equal up to sign share to within ``8 * sqrt(2 * tol)``
    (a difference of unit vectors of squared norm ``2 * tol`` moves a projection by at most six standard deviations of that norm, with probability ~1 - 1e-9 per projection); the columns are
    sorted by the first projection's magnitude, neighbours inside the window are candidates, and each candidate is confirmed by the exact dot product of the two unit columns.
    """
    from collections import OrderedDict

    # the unit columns are built at the crit dtype: a tolerance below that dtype's rounding (1e-9 against float32's 1.2e-7) rejected an exact sign-flipped copy, so the
    # tolerance is at least 16 epsilons of it (about 1.9e-6 for float32; |corr| above 0.999998 is collinear for this diagnostic)
    tol = max(float(tol), 16.0 * float(np.finfo(_crit_np_dtype()).eps))
    # _STREAM_PROJECTIONS projections, not three: the float32 tolerance makes the window 0.14 wide, and three projections let about 14000 pairs of independent noise columns of a 100000 x 10000
    # frame through to the exact confirmation (two passes over the whole matrix, 2.0 s); each further projection keeps about 8% of the chance pairs and costs no further pass over the data
    basis = np.random.default_rng(0).standard_normal((n_rows, _STREAM_PROJECTIONS))
    good, proj = _unit_projections(X, live, basis)
    window = 8.0 * float(np.sqrt(2.0 * tol)) + 1e-12
    idx = np.flatnonzero(good)
    order = np.ascontiguousarray(idx[np.argsort(np.abs(proj[idx, 0]), kind="stable")], dtype=np.int64)
    # compiled: the Python loop over every column with its window of neighbours was 1.2 s of the pass at 10000 columns
    ca, cb = _projection_candidates_njit(order, np.ascontiguousarray(proj), float(window))  # in the dtype of the projections, as the numpy loop compared them
    candidates: "list[tuple[int, int]]" = list(zip(ca.tolist(), cb.tolist()))
    cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
    # the cache is bounded in bytes, not in columns: 128 unit columns were 50 MB at 100000 rows but 5 GB at 10 million, which ran a 10M x 80 fit out of RAM in this diagnostic pass
    max_cached = int(max(2, min(_UNIT_CACHE_MAX_COLUMNS, _UNIT_CACHE_BYTES // max(1, n_rows * np.dtype(_crit_np_dtype()).itemsize))))

    def unit_of(k: int) -> "np.ndarray":
        """The unit column ``k``, from a small least-recently-used cache (a confirmed candidate is rebuilt from the frame only when it fell out)."""
        if k in cache:
            cache.move_to_end(k)
            return cache[k]
        unit = _unit_column(X, live[k])
        assert unit is not None
        cache[k] = unit
        if len(cache) > max_cached:
            cache.popitem(last=False)
        return unit

    hits: dict = {}
    ordered = sorted(candidates, key=lambda ij: (ij[1], ij[0]))
    corrs = _candidate_corrs_batch(X, live, ordered)  # one pass over the matrix for every candidate; None: confirm them one by one below
    if corrs is None and ordered and hasattr(X, "columns"):  # the columns are rows of one block (a pandas frame): the same batched confirmation over the rows
        corrs = _candidate_corrs_rows(X, live, ordered)
    done = corrs.tolist() if corrs is not None else [float("nan")] * len(ordered)
    for (i, j), c in zip(ordered, done):
        if c != c:  # a pair with a column outside the frame matrix: the exact dot product of the two unit columns
            c = float(unit_of(i) @ unit_of(j))
        if abs(abs(c) - 1.0) <= tol:
            hits.setdefault(j, []).append(i)
    return good, hits
