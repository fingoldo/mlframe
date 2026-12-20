"""One pass over the float columns of a frame matrix, shared by the stages of a fit's start: per column the NaN count, the finite count, whether a non-NaN value differs from the first
non-NaN one, and a 128-bit content digest.

The digest is four 32-bit lanes. Each lane is the sum (modulo 2**32) over the column's 32-bit words of a murmur3 finaliser of the word mixed with a key of its position (row ``i`` of a
float32 column is word ``i``; a double-precision value is the words ``2 i`` and ``2 i + 1``, low then high). A sum does not depend on the order its terms are added in, so the
digest of a column is the same whether the column is read from a row-major matrix (the lanes of a row's columns side by side, row blocks in parallel), from a column-major one, or on
its own. A changed word changes every lane (the finaliser is a bijection), so two columns that differ in one word never share a digest; two that differ in more share one with
probability about 2**-128.

At 100000 x 10000 float32 the degenerate audit (0.71 s), the fit-entry finite check (1.0 s) and the full content hash (1.19 s) each read the 4 GB matrix; this pass serves the three
(the fit memo in ``_fit_finite_memo`` keeps it for the fit)."""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import numba
import numpy as np
from numba import njit, prange

from mlframe._numba_parallel_guard import parallel_kernel_entry

_U = np.uint32
#: Position multipliers and offsets of the four lanes.
_K0, _K1, _K2, _K3 = _U(0x9E3779B1), _U(0x85EBCA77), _U(0xC2B2AE3D), _U(0x27D4EB2F)
_S0, _S1, _S2, _S3 = _U(0x7F4A7C15), _U(0x165667B1), _U(0xD3A2646C), _U(0xFD7046C5)
#: murmur3 finaliser multipliers.
_M1, _M2 = _U(0x85EBCA6B), _U(0xC2B2AE35)
#: Columns of a row-major matrix a row block walks its rows for at a time (the block's 26 bytes of partial state a column stay in the core's L2 cache: 1024 columns took 0.172 s,
#: 4096 0.159 s, 256 0.208 s for 100000 x 5000 float32).
_TILE = 4096
#: Bytes of the partial state of all row blocks (blocks are fewer when the columns are many).
_PARTIAL_BYTES = 1 << 26


class ColumnScan(NamedTuple):
    """Per column: NaN count, finite count, whether a non-NaN value differs from the first non-NaN one (``-0.0 == 0.0``; an infinity equals itself), and the ``(k, 4)`` digest lanes."""

    n_nan: np.ndarray
    n_fin: np.ndarray
    varies: np.ndarray
    lanes: np.ndarray


@njit(inline="always")
def _fmix(h):
    """The murmur3 32-bit finaliser (a bijection of the 32-bit words)."""
    h = _U(h ^ (h >> _U(16)))
    h = _U(h * _M1)
    h = _U(h ^ (h >> _U(13)))
    h = _U(h * _M2)
    return _U(h ^ (h >> _U(16)))


@njit(inline="always")
def _rotl16(u):
    """``u`` rotated by 16 bits."""
    return _U((u << _U(16)) | (u >> _U(16)))


def _partial_blocks(n: int, k: int) -> int:
    """Row blocks of a matrix scan: four a thread, at most one a row and at most :data:`_PARTIAL_BYTES` of partial state (26 bytes a column a block)."""
    return int(max(1, min(n, numba.get_num_threads() * 4, _PARTIAL_BYTES // max(26 * k, 1))))


@njit(parallel=True, nogil=True, cache=True)
def _first_values(X, lo, hi, first):
    """``first[j]``: the first non-NaN value of column ``lo + j`` of ``X`` (its last value when every one is NaN)."""
    n = X.shape[0]
    for j in prange(hi - lo):
        i = 0
        while i < n - 1 and X[i, lo + j] != X[i, lo + j]:
            i += 1
        first[j] = X[i, lo + j]


@njit(parallel=True, nogil=True, cache=True)
def _scan_rows_w1(X, B, lo, hi, first, cn, cf, var, lanes):
    """Partial scans of the float32 columns ``lo .. hi - 1`` of the row-major ``X`` (``B``: its memory as 32-bit words), a row block per task, tiles of :data:`_TILE` columns."""
    n = X.shape[0]
    k = hi - lo
    nb = cn.shape[0]
    for b in prange(nb):
        r0 = b * n // nb
        r1 = (b + 1) * n // nb
        for t0 in range(0, k, _TILE):
            t1 = min(k, t0 + _TILE)
            w = t1 - t0
            pn = cn[b, t0:t1]
            pf = cf[b, t0:t1]
            pv = var[b, t0:t1]
            fv = first[t0:t1]
            l0 = lanes[b, 0, t0:t1]
            l1 = lanes[b, 1, t0:t1]
            l2 = lanes[b, 2, t0:t1]
            l3 = lanes[b, 3, t0:t1]
            for i in range(r0, r1):
                p = _U(i)
                k0 = _U(p * _K0 + _S0)
                k1 = _U(p * _K1 + _S1)
                k2 = _U(p * _K2 + _S2)
                k3 = _U(p * _K3)
                xr = X[i, lo + t0 : lo + t1]
                br = B[i, lo + t0 : lo + t1]
                for j in range(w):
                    x = xr[j]
                    u = br[j]
                    nan = x != x
                    pn[j] += np.int32(nan)
                    pf[j] += np.int32((x - x) == 0.0)
                    pv[j] |= np.uint8((not nan) & (x != fv[j]))
                    l0[j] = _U(l0[j] + _fmix(_U(u ^ k0)))
                    l1[j] = _U(l1[j] + _fmix(_U(u + k1)))
                    l2[j] = _U(l2[j] + _fmix(_U(_rotl16(u) ^ k2)))
                    l3[j] = _U(l3[j] + _fmix(_U(_U(u ^ _S3) + k3)))


@njit(parallel=True, nogil=True, cache=True)
def _scan_rows_w2(X, B, lo, hi, first, cn, cf, var, lanes):
    """:func:`_scan_rows_w1` for double-precision columns: ``B`` holds two words a value (low, then high), the words of row ``i`` at positions ``2 i`` and ``2 i + 1``."""
    n = X.shape[0]
    k = hi - lo
    nb = cn.shape[0]
    for b in prange(nb):
        r0 = b * n // nb
        r1 = (b + 1) * n // nb
        for t0 in range(0, k, _TILE):
            t1 = min(k, t0 + _TILE)
            w = t1 - t0
            pn = cn[b, t0:t1]
            pf = cf[b, t0:t1]
            pv = var[b, t0:t1]
            fv = first[t0:t1]
            l0 = lanes[b, 0, t0:t1]
            l1 = lanes[b, 1, t0:t1]
            l2 = lanes[b, 2, t0:t1]
            l3 = lanes[b, 3, t0:t1]
            for i in range(r0, r1):
                pa = _U(2 * i)
                pb = _U(2 * i + 1)
                a0 = _U(pa * _K0 + _S0)
                a1 = _U(pa * _K1 + _S1)
                a2 = _U(pa * _K2 + _S2)
                a3 = _U(pa * _K3)
                b0 = _U(pb * _K0 + _S0)
                b1 = _U(pb * _K1 + _S1)
                b2 = _U(pb * _K2 + _S2)
                b3 = _U(pb * _K3)
                xr = X[i, lo + t0 : lo + t1]
                br = B[i, 2 * (lo + t0) : 2 * (lo + t1)]
                for j in range(w):
                    x = xr[j]
                    u = br[2 * j]
                    v = br[2 * j + 1]
                    nan = x != x
                    pn[j] += np.int32(nan)
                    pf[j] += np.int32((x - x) == 0.0)
                    pv[j] |= np.uint8((not nan) & (x != fv[j]))
                    l0[j] = _U(l0[j] + _fmix(_U(u ^ a0)) + _fmix(_U(v ^ b0)))
                    l1[j] = _U(l1[j] + _fmix(_U(u + a1)) + _fmix(_U(v + b1)))
                    l2[j] = _U(l2[j] + _fmix(_U(_rotl16(u) ^ a2)) + _fmix(_U(_rotl16(v) ^ b2)))
                    l3[j] = _U(l3[j] + _fmix(_U(_U(u ^ _S3) + a3)) + _fmix(_U(_U(v ^ _S3) + b3)))


@njit(parallel=True, nogil=True, cache=True)
def _merge_partials(cn, cf, var, lanes, n_nan, n_fin, varies, out_lanes):
    """The per-column totals of the row blocks' partial scans (columns in parallel)."""
    nb = cn.shape[0]
    k = cn.shape[1]
    for j in prange(k):
        a = np.int64(0)
        f = np.int64(0)
        v = np.uint8(0)
        s0 = _U(0)
        s1 = _U(0)
        s2 = _U(0)
        s3 = _U(0)
        for b in range(nb):
            a += cn[b, j]
            f += cf[b, j]
            v |= var[b, j]
            s0 = _U(s0 + lanes[b, 0, j])
            s1 = _U(s1 + lanes[b, 1, j])
            s2 = _U(s2 + lanes[b, 2, j])
            s3 = _U(s3 + lanes[b, 3, j])
        n_nan[j] = a
        n_fin[j] = f
        varies[j] = v != 0
        out_lanes[j, 0] = s0
        out_lanes[j, 1] = s1
        out_lanes[j, 2] = s2
        out_lanes[j, 3] = s3


@njit(nogil=True, cache=True)
def _scan_column_w1(x, b, out, lanes, q):
    """The scan of the contiguous float32 column ``x`` (``b``: its words) into ``out[:, q]`` (NaN count, finite count, varies) and ``lanes[q]``."""
    n = x.shape[0]
    for t in range(3):
        out[t, q] = 0
    for t in range(4):
        lanes[q, t] = 0
    if n == 0:
        return
    i0 = 0
    while i0 < n - 1 and x[i0] != x[i0]:
        i0 += 1
    first = x[i0]
    cn = np.int64(0)
    cf = np.int64(0)
    v = np.uint8(0)
    s0 = _U(0)
    s1 = _U(0)
    s2 = _U(0)
    s3 = _U(0)
    k0 = _S0  # the position keys of row i, carried by adding the multipliers (a multiply a key a row cost 0.365 against 0.303 s for 100000 x 5000)
    k1 = _S1
    k2 = _S2
    k3 = _U(0)
    for i in range(n):
        xv = x[i]
        u = b[i]
        nan = xv != xv
        cn += np.int64(nan)
        cf += np.int64((xv - xv) == 0.0)
        v |= np.uint8((not nan) & (xv != first))
        s0 = _U(s0 + _fmix(_U(u ^ k0)))
        s1 = _U(s1 + _fmix(_U(u + k1)))
        s2 = _U(s2 + _fmix(_U(_rotl16(u) ^ k2)))
        s3 = _U(s3 + _fmix(_U(_U(u ^ _S3) + k3)))
        k0 = _U(k0 + _K0)
        k1 = _U(k1 + _K1)
        k2 = _U(k2 + _K2)
        k3 = _U(k3 + _K3)
    out[0, q] = cn
    out[1, q] = cf
    out[2, q] = v
    lanes[q, 0] = s0
    lanes[q, 1] = s1
    lanes[q, 2] = s2
    lanes[q, 3] = s3


@njit(nogil=True, cache=True)
def _scan_column_w2(x, b, out, lanes, q):
    """:func:`_scan_column_w1` for a contiguous double-precision column (``b``: two words a value, low then high)."""
    n = x.shape[0]
    for t in range(3):
        out[t, q] = 0
    for t in range(4):
        lanes[q, t] = 0
    if n == 0:
        return
    i0 = 0
    while i0 < n - 1 and x[i0] != x[i0]:
        i0 += 1
    first = x[i0]
    cn = np.int64(0)
    cf = np.int64(0)
    v = np.uint8(0)
    s0 = _U(0)
    s1 = _U(0)
    s2 = _U(0)
    s3 = _U(0)
    a0 = _S0  # the keys of word 2 i, carried as in :func:`_scan_column_w1`; word 2 i + 1 adds one multiplier more
    a1 = _S1
    a2 = _S2
    a3 = _U(0)
    d0 = _U(_K0 + _K0)
    d1 = _U(_K1 + _K1)
    d2 = _U(_K2 + _K2)
    d3 = _U(_K3 + _K3)
    for i in range(n):
        xv = x[i]
        nan = xv != xv
        cn += np.int64(nan)
        cf += np.int64((xv - xv) == 0.0)
        v |= np.uint8((not nan) & (xv != first))
        u = b[2 * i]
        w = b[2 * i + 1]
        s0 = _U(s0 + _fmix(_U(u ^ a0)) + _fmix(_U(w ^ _U(a0 + _K0))))
        s1 = _U(s1 + _fmix(_U(u + a1)) + _fmix(_U(w + _U(a1 + _K1))))
        s2 = _U(s2 + _fmix(_U(_rotl16(u) ^ a2)) + _fmix(_U(_rotl16(w) ^ _U(a2 + _K2))))
        s3 = _U(s3 + _fmix(_U(_U(u ^ _S3) + a3)) + _fmix(_U(_U(w ^ _S3) + _U(a3 + _K3))))
        a0 = _U(a0 + d0)
        a1 = _U(a1 + d1)
        a2 = _U(a2 + d2)
        a3 = _U(a3 + d3)
    out[0, q] = cn
    out[1, q] = cf
    out[2, q] = v
    lanes[q, 0] = s0
    lanes[q, 1] = s1
    lanes[q, 2] = s2
    lanes[q, 3] = s3


@njit(parallel=True, nogil=True, cache=True)
def _scan_colmajor_w1(XT, BT, out, lanes):
    """:func:`_scan_column_w1` of every row of the C-contiguous ``(k, n)`` float32 ``XT`` (a column-major matrix's columns), rows in parallel."""
    for q in prange(XT.shape[0]):
        _scan_column_w1(XT[q], BT[q], out, lanes, q)


@njit(parallel=True, nogil=True, cache=True)
def _scan_colmajor_w2(XT, BT, out, lanes):
    """:func:`_scan_colmajor_w1` for double precision."""
    for q in prange(XT.shape[0]):
        _scan_column_w2(XT[q], BT[q], out, lanes, q)


def _float_kind(a: np.ndarray) -> int:
    """Words a value of the float array ``a`` (1 for float32, 2 for double precision), 0 for another dtype."""
    if a.dtype == np.float32:
        return 1
    if a.dtype == np.float64:  # Intentional float64: dtype dispatch, not a cast
        return 2
    return 0


def scan_matrix(M: np.ndarray, lo: int = 0, hi: Optional[int] = None) -> Optional[ColumnScan]:
    """The :class:`ColumnScan` of the columns ``lo .. hi - 1`` of the 2-D float32 / double-precision ``M``: row blocks in parallel for a C-contiguous ``M``, columns in parallel for an
    F-contiguous one. ``None`` for another dtype or layout."""
    if not isinstance(M, np.ndarray) or M.ndim != 2:
        return None
    r = _float_kind(M)
    if not r:
        return None
    n, K = M.shape
    hi = K if hi is None else int(hi)
    lo = int(lo)
    k = hi - lo
    if k <= 0 or lo < 0 or hi > K:
        return None
    n_nan = np.empty(k, dtype=np.int64)
    n_fin = np.empty(k, dtype=np.int64)
    varies = np.empty(k, dtype=np.bool_)
    lanes = np.empty((k, 4), dtype=np.uint32)
    if M.flags.c_contiguous and n > 0:
        B = M.view(np.uint32)
        nb = _partial_blocks(n, k)
        first = np.empty(k, dtype=M.dtype)
        cn = np.zeros((nb, k), dtype=np.int32)
        cf = np.zeros((nb, k), dtype=np.int32)
        var = np.zeros((nb, k), dtype=np.uint8)
        part = np.zeros((nb, 4, k), dtype=np.uint32)
        with parallel_kernel_entry():
            _first_values(M, lo, hi, first)
            (_scan_rows_w1 if r == 1 else _scan_rows_w2)(M, B, lo, hi, first, cn, cf, var, part)
            _merge_partials(cn, cf, var, part, n_nan, n_fin, varies, lanes)
        return ColumnScan(n_nan, n_fin, varies, lanes)
    if M.flags.f_contiguous:
        XT = M.T[lo:hi]
        out = np.empty((3, k), dtype=np.int64)
        with parallel_kernel_entry():
            (_scan_colmajor_w1 if r == 1 else _scan_colmajor_w2)(XT, XT.view(np.uint32), out, lanes)
        return ColumnScan(out[0].copy(), out[1].copy(), out[2] != 0, lanes)
    return None


def scan_column(x: Any) -> Optional[ColumnScan]:
    """The :class:`ColumnScan` (one column) of a 1-D float32 / double-precision array, read contiguously (a strided one is copied first). ``None`` for another dtype."""
    a = np.asarray(x)
    if a.ndim != 1:
        return None
    r = _float_kind(a)
    if not r:
        return None
    a = np.ascontiguousarray(a)
    out = np.empty((3, 1), dtype=np.int64)
    lanes = np.empty((1, 4), dtype=np.uint32)
    (_scan_column_w1 if r == 1 else _scan_column_w2)(a, a.view(np.uint32), out, lanes, 0)
    return ColumnScan(out[0], out[1], out[2] != 0, lanes)


def lanes_digest(lanes: np.ndarray) -> bytes:
    """The 16 digest bytes of one column's four lanes (little-endian words, lane order)."""
    return np.ascontiguousarray(lanes, dtype="<u4").tobytes()


def lanes_key(lanes: np.ndarray) -> "tuple[int, int]":
    """One column's four lanes as two 64-bit integers (the content key of the degenerate audit)."""
    w = [int(v) for v in lanes]
    return w[0] | (w[1] << 32), w[2] | (w[3] << 32)


def column_matrix(c: Any) -> "tuple[np.ndarray, int] | None":
    """``(M, j)`` when the 1-D float ``c`` is column ``j`` of a 2-D ``(n, K)`` matrix ``M`` that :func:`scan_matrix` reads in one pass: a C-contiguous ``(n, K)`` array (a frame built from
    a 2-D array), an F-contiguous one, or the transpose of a C-contiguous ``(K, n)`` block (pandas' own block, each column a contiguous row of it).
    ``None`` otherwise."""
    if not isinstance(c, np.ndarray) or c.ndim != 1 or not _float_kind(c):
        return None
    base = c.base
    if not (isinstance(base, np.ndarray) and base.ndim == 2 and base.dtype == c.dtype):
        return None
    n = int(c.shape[0])
    item = c.dtype.itemsize
    off = c.__array_interface__["data"][0] - base.__array_interface__["data"][0]
    if off < 0 or off % item:
        return None
    if base.flags.c_contiguous and base.shape[0] == n and c.strides[0] == base.strides[0] and off // item < base.shape[1]:
        return base, off // item
    step = item * n
    if not c.flags.c_contiguous or step == 0 or off % step:
        return None
    if base.flags.f_contiguous and base.shape[0] == n and off // step < base.shape[1]:
        return base, off // step
    if base.flags.c_contiguous and base.shape[1] == n and off // step < base.shape[0]:
        return base.T, off // step
    return None


def matrix_scan(M: np.ndarray) -> Optional[ColumnScan]:
    """:func:`scan_matrix` of the whole ``M``, recorded for the fit in flight (``_fit_finite_memo``): the degenerate audit, the fit-entry finite check and the full content hash read the
    same frame matrix, and the first of them to run pays the one pass."""
    from ._fit_finite_memo import cached_matrix_scan, record_matrix_scan

    got: "ColumnScan | None" = cached_matrix_scan(M)
    if got is not None:
        return got
    got = scan_matrix(M)
    if got is not None:
        record_matrix_scan(M, got)
    return got


#: Float dtypes whose column digest in the full content hash is the scan's lanes.
_SCAN_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))  # Intentional float64: the two float widths the column scan reads
#: Fewest columns of one matrix the content hash reads by one scan of the matrix (fewer are scanned one by one).
_MATRIX_SCAN_MIN_COLUMNS = 16


def column_scan_digest(values: Any) -> Optional[bytes]:
    """The 16 digest bytes of one float32 / double-precision column scanned on its own, ``None`` for another dtype."""
    got = scan_column(values)
    return None if got is None else lanes_digest(got.lanes[0])


def matrix_scan_digests(views: list, matrix: Optional[np.ndarray] = None) -> "tuple[list, list]":
    """``(digests, singles)`` for the ``(name, values, categories)`` columns: ``digests[i]`` the scan digest of each float column that is a view of a frame matrix read by one scan (the
    whole matrix when the columns are most of it, recorded for the fit; their column range when they fill most of it), else ``None``; ``singles`` the positions of the other float
    columns, each to be scanned on its own. ``matrix``: the caller's ``(n, len(views))`` matrix whose column ``i`` is ``views[i]`` (a frame of one block), read without resolving each
    column's matrix (6 us a column, 10000 of them at 100000 x 10000)."""
    digests: list = [None] * len(views)
    groups: dict = {}
    singles: list = []
    whole = matrix is not None and matrix.ndim == 2 and matrix.shape[1] == len(views) and matrix.dtype in _SCAN_DTYPES
    if whole and matrix is not None and (matrix.flags.c_contiguous or matrix.flags.f_contiguous):
        groups[0] = (matrix, [(i, i) for i in range(len(views))])
        views = []  # every column is in the one group
    for i, (_name, vals, categories) in enumerate(views):
        if categories is not None or not isinstance(vals, np.ndarray) or vals.ndim != 1 or vals.dtype not in _SCAN_DTYPES:
            continue
        w = column_matrix(vals)
        if w is None:
            singles.append(i)
            continue
        M = w[0]
        key = (M.__array_interface__["data"][0], M.shape, M.strides, M.dtype.str)
        groups.setdefault(key, (M, []))[1].append((i, w[1]))
    for M, members in groups.values():
        js = [j for _i, j in members]
        lo, hi = min(js), max(js) + 1
        scan, base = None, 0
        if len(members) >= _MATRIX_SCAN_MIN_COLUMNS:
            if 2 * len(members) >= M.shape[1]:
                scan = matrix_scan(M)
            elif 2 * len(members) >= hi - lo:
                scan, base = scan_matrix(M, lo, hi), lo
        if scan is None:
            singles.extend(i for i, _j in members)
            continue
        for i, j in members:
            digests[i] = lanes_digest(scan.lanes[j - base])
    return digests, sorted(singles)
