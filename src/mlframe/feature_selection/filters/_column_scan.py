"""Which columns are finite and non-constant: one pass over every column, on the host or on the device.

The binned-aggregate family tests each candidate column of a wide frame (``_auto_detect_numeric_cols``, the group pre-selection of ``_binned_agg_cheap_mi``) with ``np.isfinite(v).all()``, ``np.min(v)`` and
``np.max(v)``: three passes of numpy per column, 18 ms for a 500000-row float32 column (the numpy of this host reduces float32 at 2 GB/s), 7.4 s for 405 columns. ``scan_columns`` makes ONE pass per column and
returns ``(all finite, minimum, maximum)`` of each: on the host through a parallel numba kernel over row blocks, on the device through ``isfinite`` / ``min`` / ``max`` reductions of a stacked block of columns. The
verdicts are exact (a finite flag and two order statistics), so both backends answer alike. Host or device is chosen per call from the kernel-tuning entry ``column_scan_backend`` (work = rows x columns),
else from the ``DEVICE_FALLBACK_ROWS`` floor.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Any, cast

import numba
import numpy as np
from numba import prange

from ._device_sort_safe import releases_cached_blocks
from ._fe_frame_device_store import frame_columns
from ._ktc_fallback import host_device_sweep, ktc_device_chooser, rows_fallback

logger = logging.getLogger(__name__)

__all__ = ["scan_columns", "finite_non_constant"]

#: rows x columns from which the device scans before a sweep has run.
DEVICE_FALLBACK_ROWS = 20_000_000
#: host bytes of one device block (the stacked copy of its columns).
_BLOCK_BYTES = 128 * 1024 * 1024
_SWEEP_COLS = 40
_SWEEP_ROWS = [_SWEEP_COLS * r for r in (10_000, 50_000, 250_000, 1_000_000)]
_SALT = 2


#: rows per block of the matrix pass.
_ROW_BLOCK = 512


@numba.njit(cache=True, nogil=True, parallel=True)
def _scan_matrix_njit(m, ok_out, lo_out, hi_out):
    """Per column of the ``(n, k)`` matrix ``m``: whether all values are finite, and the minimum and maximum of the finite ones, in one row-major pass over row blocks in parallel."""
    n, k = m.shape
    nb = (n + _ROW_BLOCK - 1) // _ROW_BLOCK
    ok = np.ones((nb, k), dtype=np.bool_)
    lo = np.full((nb, k), np.inf)
    hi = np.full((nb, k), -np.inf)
    for b in prange(nb):
        for i in range(b * _ROW_BLOCK, min(n, b * _ROW_BLOCK + _ROW_BLOCK)):
            for j in range(k):
                x = m[i, j]
                if not np.isfinite(x):
                    ok[b, j] = False
                else:
                    if x < lo[b, j]:
                        lo[b, j] = x
                    if x > hi[b, j]:
                        hi[b, j] = x
    for j in range(k):
        good = True
        mn = np.inf
        mx = -np.inf
        for b in range(nb):
            good = good and ok[b, j]
            mn = min(mn, lo[b, j])
            mx = max(mx, hi[b, j])
        ok_out[j] = good
        lo_out[j] = mn
        hi_out[j] = mx


@numba.njit(cache=True, nogil=True, parallel=True)
def _scan_column_njit(v, n_blocks):
    """``(all finite, min, max)`` of one contiguous column over ``n_blocks`` row blocks in parallel (the minimum and maximum are those of the finite values)."""
    n = v.shape[0]
    step = (n + n_blocks - 1) // n_blocks
    ok = np.ones(n_blocks, dtype=np.bool_)
    lo = np.full(n_blocks, np.inf)
    hi = np.full(n_blocks, -np.inf)
    for b in prange(n_blocks):
        for i in range(b * step, min(n, b * step + step)):
            x = v[i]
            if not np.isfinite(x):
                ok[b] = False
            else:
                if x < lo[b]:
                    lo[b] = x
                if x > hi[b]:
                    hi[b] = x
    return ok.all(), lo.min(), hi.max()


def _partition(columns):
    """``([(matrix, positions, column index of each)], other positions)``: the inputs that are column views of one C-contiguous ``(n, K)`` matrix, grouped by that matrix (a frame built from a 2-D
    array: a column is then ``K * itemsize`` bytes apart row to row and a pass down it costs a cache line an element: 15 ms for 500000 rows, 13 GB of traffic for 400 columns), and the rest. A matrix is
    scanned as a whole only when the inputs are a sizeable share of its columns."""
    groups: dict = {}
    other: list = []
    for pos, c in enumerate(columns):
        base = c.base
        if (
            isinstance(base, np.ndarray)
            and base.ndim == 2
            and base.flags.c_contiguous
            and c.ndim == 1
            and base.shape[0] == c.shape[0]
            and base.dtype == c.dtype
            and c.strides[0] == base.strides[0]
        ):
            off = c.__array_interface__["data"][0] - base.__array_interface__["data"][0]
            item = base.dtype.itemsize
            if 0 <= off and off % item == 0 and off // item < base.shape[1]:
                groups.setdefault(id(base), (base, [], []))
                groups[id(base)][1].append(pos)
                groups[id(base)][2].append(off // item)
                continue
        other.append(pos)
    kept = []
    for base, positions, idx in groups.values():
        if len(positions) * 4 >= base.shape[1]:
            kept.append((base, positions, np.asarray(idx, dtype=np.int64)))
        else:
            other.extend(positions)
    return kept, sorted(other)


def _scan_host(columns):
    """The host scan: one row-major parallel pass over each base matrix of strided column views, one parallel pass per other column."""
    k = len(columns)
    finite = np.empty(k, dtype=bool)
    lo = np.empty(k, dtype=np.float64)  # Intentional float64: the minimum and maximum of float32 and float64 columns are compared exactly
    hi = np.empty(k, dtype=np.float64)  # Intentional float64: the minimum and maximum of float32 and float64 columns are compared exactly
    groups, other = _partition(columns)
    for m, positions, idx in groups:
        f = np.empty(m.shape[1], dtype=np.bool_)
        a = np.empty(m.shape[1], dtype=np.float64)  # Intentional float64: the minimum and maximum of float32 and float64 columns are compared exactly
        b = np.empty(m.shape[1], dtype=np.float64)  # Intentional float64: the minimum and maximum of float32 and float64 columns are compared exactly
        _scan_matrix_njit(m, f, a, b)
        finite[positions], lo[positions], hi[positions] = f[idx], a[idx], b[idx]
    for j in other:
        v = np.ascontiguousarray(columns[j])
        finite[j], lo[j], hi[j] = _scan_column_njit(v, int(max(1, min(64, v.shape[0] // 65_536))))
    return finite, lo, hi


_KERNEL_SRC = r"""
extern "C" __global__ void column_scan(const {T}* __restrict__ m, const long long n, const int b, const int rows_per_chunk, double* __restrict__ part_lo, double* __restrict__ part_hi,  // dtype-ok: the partial minima / maxima buffers are allocated double by the caller so float32 and double columns compare exactly
                                       unsigned char* __restrict__ part_bad) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= b) return;
    const long long r0 = (long long)blockIdx.y * rows_per_chunk;
    const long long r1 = min(n, r0 + rows_per_chunk);
    {T} mn = ({T})(1.0 / 0.0), mx = -({T})(1.0 / 0.0);
    unsigned char bad = 0;
    for (long long i = r0; i < r1; ++i) {
        const {T} x = m[i * b + j];
        if (!isfinite(x)) { bad = 1; } else { mn = fmin(mn, x); mx = fmax(mx, x); }
    }
    const long long o = (long long)blockIdx.y * b + j;
    part_lo[o] = (double)mn; part_hi[o] = (double)mx; part_bad[o] = bad;
}
"""
_KERNELS: dict = {}
_KERNEL_LOCK = threading.Lock()
_ROWS_PER_CHUNK = 256
_THREADS = 128


def _kernel(cp, dtype):
    """The compiled one-pass scan kernel for ``dtype`` (float32 or double)."""
    key = np.dtype(dtype).str
    with _KERNEL_LOCK:
        if key not in _KERNELS:
            ctype = "float" if np.dtype(dtype) == np.float32 else "double"
            _KERNELS[key] = cp.RawModule(code=_KERNEL_SRC.replace("{T}", ctype)).get_function("column_scan")
        return _KERNELS[key]


@releases_cached_blocks
def scan_matrix_device(md: Any) -> Any:
    """``(all finite, min, max)`` per column of the device matrix ``md`` ``(n, b)`` (float32 or double, C order): ONE pass over the matrix, a thread per column and row chunk (the reads of a warp are
    consecutive columns of one row, coalesced), partial results per chunk reduced on the device; the three results come back to the host."""
    import cupy as cp

    n, b = int(md.shape[0]), int(md.shape[1])
    chunks = -(-n // _ROWS_PER_CHUNK)
    lo = cp.empty((chunks, b), dtype=cp.float64)  # Intentional float64: exact comparison of the ends of float32 and float64 columns
    hi = cp.empty((chunks, b), dtype=cp.float64)  # Intentional float64: exact comparison of the ends of float32 and float64 columns
    bad = cp.empty((chunks, b), dtype=cp.uint8)
    _kernel(cp, md.dtype)(
        ((b + _THREADS - 1) // _THREADS, chunks), (_THREADS,), (md, np.int64(n), np.int32(b), np.int32(_ROWS_PER_CHUNK), lo, hi, bad)
    )  # launch-ok: 128 threads a column tile, one chunk of rows a block row
    return cp.asnumpy(~bad.any(axis=0)), cp.asnumpy(lo.min(axis=0)), cp.asnumpy(hi.max(axis=0))


def _scan_device(columns, tags=None):
    """The device scan of blocks of columns: each block is the frame store's device columns when it holds them, else uploaded as an ``(n, b)`` row-major matrix (a row-wise copy of the views of one
    matrix; separate columns go up as rows by :func:`_loose_rows_device`, turned over on the device) and scanned by :func:`scan_matrix_device`; a failure raises.
    """
    import cupy as cp

    k = len(columns)
    n = int(columns[0].shape[0])
    dt = np.result_type(*[c.dtype for c in columns])
    # Intentional float64: the dtypes this device scan accepts
    if dt not in (np.float32, np.float64):
        raise TypeError(f"device column scan takes single or double precision columns, got {dt}")
    col_block = max(1, _BLOCK_BYTES // max(1, n * int(np.dtype(dt).itemsize)))
    finite = np.empty(k, dtype=bool)
    lo = np.empty(k, dtype=np.float64)  # Intentional float64: exact comparison of the ends
    hi = np.empty(k, dtype=np.float64)  # Intentional float64: exact comparison of the ends

    def run(block_host, positions, rows_are_columns=False):
        """Upload one ``(n, b)`` block (or take the frame store's device columns) and store the scan of its columns at ``positions``; ``rows_are_columns`` marks a ``(b, n)`` block, turned over on the device."""
        stored = frame_columns([columns[p] for p in positions], dt, None if tags is None else [tags[p] for p in positions], lookup_only=True)
        if stored is not None:
            md = cp.stack(stored, axis=1)
        elif rows_are_columns:
            md = cp.ascontiguousarray(
                _loose_rows_device(columns, positions, dt).T
            )  # the loose columns go up as rows with no host stack, turned over on the device
        else:
            md = cp.asarray(np.ascontiguousarray(block_host, dtype=dt))
        f, a, z = scan_matrix_device(md)
        finite[positions], lo[positions], hi[positions] = f, a, z

    groups, other = _partition(columns)
    for m, positions, idx in groups:
        for j0 in range(0, len(positions), col_block):
            sel = idx[j0 : j0 + col_block]
            # a run of neighbouring columns is a plain slice (the advanced index of a (500000, 400) matrix took 4 s)
            part = (
                m[:, int(sel[0]) : int(sel[-1]) + 1]
                if sel.size and int(sel[-1]) - int(sel[0]) + 1 == sel.size and bool((np.diff(sel) == 1).all())
                else m[:, sel]
            )
            run(part, positions[j0 : j0 + col_block])
    for j0 in range(0, len(other), col_block):
        pos = other[j0 : j0 + col_block]
        run(None, pos, rows_are_columns=True)  # nothing is built on the host before the store lookup
    return finite, lo, hi


@numba.njit(cache=True, nogil=True, parallel=True)
def _variance_matrix_njit(m, shift, var_out):
    """Population variance of every column of the ``(n, k)`` matrix ``m`` from shifted sums (``shift`` = one value of the column, so the sums stay small): one row-major pass over row blocks in parallel;
    a column with a non-finite value gets NaN."""
    n, k = m.shape
    nb = (n + _ROW_BLOCK - 1) // _ROW_BLOCK
    s1 = np.zeros((nb, k))
    s2 = np.zeros((nb, k))
    for b in prange(nb):
        for i in range(b * _ROW_BLOCK, min(n, b * _ROW_BLOCK + _ROW_BLOCK)):
            for j in range(k):
                # Intentional float64: the shifted double sums of the variance reference
                d = np.float64(m[i, j]) - shift[j]
                s1[b, j] += d
                s2[b, j] += d * d
    for j in range(k):
        a = 0.0
        c = 0.0
        for b in range(nb):
            a += s1[b, j]
            c += s2[b, j]
        v = (c - a * a / n) / n
        var_out[j] = v if np.isfinite(v) else np.nan


@numba.njit(cache=True, nogil=True, parallel=True)
def _variance_rows_njit(mt, shift, var_out):
    """:func:`_variance_matrix_njit` for the TRANSPOSED ``(k, n)`` matrix ``mt`` (one contiguous row per column): the same row blocks, the same order of the sums, so the same values; the columns run in parallel."""
    k, n = mt.shape
    nb = (n + _ROW_BLOCK - 1) // _ROW_BLOCK
    for j in prange(k):
        a = 0.0
        c = 0.0
        for b in range(nb):
            s1 = 0.0
            s2 = 0.0
            for i in range(b * _ROW_BLOCK, min(n, b * _ROW_BLOCK + _ROW_BLOCK)):
                # Intentional float64: the shifted double sums of the variance reference
                d = np.float64(mt[j, i]) - shift[j]
                s1 += d
                s2 += d * d
            a += s1
            c += s2
        v = (c - a * a / n) / n
        var_out[j] = v if np.isfinite(v) else np.nan


_VAR_KERNEL_SRC = r"""
extern "C" __global__ void column_moments(const {T}* __restrict__ m, const long long n, const int b, const int rows_per_chunk, const double* __restrict__ shift, double* __restrict__ p1,  // dtype-ok: shift and the partial sums are allocated double by the caller (shifted double sums)
                                          double* __restrict__ p2) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= b) return;
    const long long r0 = (long long)blockIdx.y * rows_per_chunk;
    const long long r1 = min(n, r0 + rows_per_chunk);
    const double c = shift[j];
    double s1 = 0.0, s2 = 0.0;
    for (long long i = r0; i < r1; ++i) {
        const double d = (double)m[i * b + j] - c;
        s1 += d; s2 += d * d;
    }
    const long long o = (long long)blockIdx.y * b + j;
    p1[o] = s1; p2[o] = s2;
}
"""
_VAR_KERNELS: dict = {}


def _var_kernel(cp: Any, dtype: Any) -> Any:
    """The compiled shifted-moments kernel for ``dtype`` (float32 or double), compiled once per dtype under the registry lock."""
    key = np.dtype(dtype).str
    with _KERNEL_LOCK:
        if key not in _VAR_KERNELS:
            _VAR_KERNELS[key] = cp.RawModule(code=_VAR_KERNEL_SRC.replace("{T}", "float" if np.dtype(dtype) == np.float32 else "double")).get_function(
                "column_moments"
            )
        return _VAR_KERNELS[key]


@releases_cached_blocks
def variance_matrix_device(md: Any) -> Any:
    """Population variance per column of the device matrix ``md`` ``(n, b)`` (float32 / double) from shifted double sums, one pass, partials per row chunk reduced on the device (NaN where a value is
    not finite); returned on the host."""
    import cupy as cp

    n, b = int(md.shape[0]), int(md.shape[1])
    var_kernel = _var_kernel(cp, md.dtype)
    chunks = -(-n // _ROWS_PER_CHUNK)
    # Intentional float64: the shift of the variance is taken in double
    shift = md[0].astype(cp.float64)
    p1 = cp.empty((chunks, b), dtype=cp.float64)  # Intentional float64: shifted sums of squares
    p2 = cp.empty((chunks, b), dtype=cp.float64)  # Intentional float64: shifted sums of squares
    var_kernel(
        ((b + _THREADS - 1) // _THREADS, chunks), (_THREADS,), (md, np.int64(n), np.int32(b), np.int32(_ROWS_PER_CHUNK), shift, p1, p2)
    )  # launch-ok: 128 threads a column tile, a chunk of rows a block row
    a, c = p1.sum(axis=0), p2.sum(axis=0)
    v = (c - a * a / n) / n
    return cp.asnumpy(cp.where(cp.isfinite(v), v, cp.nan))


def _variances_of_stored(columns: Sequence[np.ndarray], tags: "Sequence[Any] | None") -> "np.ndarray | None":
    """The variances of ``columns`` from the frame store's device copies, stacked into ``(n, b)`` blocks on the device; ``None`` unless the store holds every column (nothing is uploaded)."""
    try:
        dt = np.result_type(*[c.dtype for c in columns])
        if dt not in (np.float32, np.float64):  # Intentional float64: the dtypes the device variance kernel accepts
            return None
        stored = frame_columns(list(columns), dt, None if tags is None else list(tags), lookup_only=True)
        if stored is None:
            return None
        import cupy as cp

        col_block = max(1, _BLOCK_BYTES // max(1, int(columns[0].shape[0]) * int(np.dtype(dt).itemsize)))
        out = np.empty(len(columns), dtype=np.float64)  # Intentional float64: variances
        for j0 in range(0, len(stored), col_block):
            out[j0 : j0 + col_block] = variance_matrix_device(cp.stack(stored[j0 : j0 + col_block], axis=1))
        return out
    except Exception as exc:  # no device / out of memory: the host kernels answer
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(
            logger,
            "column_variances_stored_failed",
            logging.WARNING,
            "device variances of stored columns failed (%s: %s); the host computes them",
            type(exc).__name__,
            exc,
        )
        return None


def _row_of_column_matrix(c: np.ndarray) -> "tuple[np.ndarray, int] | None":
    """``(rows, j)`` when the 1-D ``c`` is the row ``j`` of a C-contiguous ``(k, n)`` matrix ``rows`` of its dtype: a row of pandas' float block (``(k, n)``, C order), or a column of a column-major
    ``(n, k)`` base (``rows`` is then its transpose); else ``None``."""
    base = c.base
    if not (isinstance(base, np.ndarray) and base.ndim == 2 and c.ndim == 1 and base.dtype == c.dtype and c.strides[0] == c.itemsize):
        return None
    n = int(c.shape[0])
    if base.flags.c_contiguous and base.shape[1] == n:
        rows = base
    elif base.flags.f_contiguous and base.shape[0] == n:
        rows = base.T
    else:
        return None
    step = n * c.itemsize
    off = c.__array_interface__["data"][0] - rows.__array_interface__["data"][0]
    if off < 0 or off % step or off // step >= rows.shape[0]:
        return None
    return rows, off // step


def _loose_rows_device(columns: Sequence[np.ndarray], positions: Sequence[int], dt: Any) -> Any:
    """The columns at ``positions`` as the rows of a ``(b, n)`` device array of ``dt``, uploaded with no host stack: neighbouring rows of one ``(k, n)`` matrix (pandas' float block, or the
    transpose of a column-major base) go up as one copy, any other column on its own."""
    import cupy as cp

    part = list(positions)
    rows = cp.empty((len(part), int(columns[part[0]].shape[0])), dtype=dt)
    r = 0
    while r < len(part):
        c = np.asarray(columns[part[r]])
        at = _row_of_column_matrix(c) if c.dtype == dt else None
        if at is None:
            rows[r].set(np.ascontiguousarray(c, dtype=dt))
            r += 1
            continue
        base, j = at
        r1 = r + 1
        while r1 < len(part):
            nxt = np.asarray(columns[part[r1]])
            got = _row_of_column_matrix(nxt) if nxt.dtype == dt else None
            if got is None or got[0] is not base or got[1] != j + (r1 - r):
                break
            r1 += 1
        rows[r:r1].set(base[j : j + (r1 - r)])
        r = r1
    return rows


def _loose_variances_device(columns: Sequence[np.ndarray], positions: Sequence[int]) -> np.ndarray:
    """The device variances of the columns at ``positions`` that are not views of one row-major matrix, from blocks uploaded by :func:`_loose_rows_device`."""
    import cupy as cp

    dt = np.result_type(*[columns[p].dtype for p in positions])
    n = int(columns[positions[0]].shape[0])
    col_block = max(1, _BLOCK_BYTES // max(1, n * int(np.dtype(dt).itemsize)))
    out = np.empty(len(positions), dtype=np.float64)  # Intentional float64: variances
    for j0 in range(0, len(positions), col_block):
        part = list(positions[j0 : j0 + col_block])
        rows = _loose_rows_device(columns, part, dt)
        out[j0 : j0 + len(part)] = variance_matrix_device(cp.ascontiguousarray(rows.T))
        del rows
    return out


def column_variances(columns: Sequence[np.ndarray], device: "bool | None" = None, tags: "Sequence[Any] | None" = None) -> np.ndarray:
    """Population variance of each 1-D column (NaN for a column with a non-finite value): shifted double-precision sums in one pass (the host kernel reads the base matrix of a frame row-major, the device
    kernel a block uploaded as ``(n, b)``). Values agree with ``np.var`` to double rounding of the sums (the columns' own float32 ``np.var`` is the less accurate of the two).

    Columns the frame store already holds on the device (``tags`` as in :func:`frame_columns`) are read there: no host stack of loose columns (0.6 s for the subsample frame of the binned-aggregate
    family inside the 100000 x 1000 fit) and nothing crosses the bus. ``device=False`` keeps everything on the host."""
    k = len(columns)
    out = np.empty(k, dtype=np.float64)  # Intentional float64: variances
    if k == 0:
        return out
    if device is not False:
        stored = _variances_of_stored(columns, tags)
        if stored is not None:
            return stored
    use_device = column_scan_device_chosen(int(columns[0].shape[0]), k) if device is None else device
    groups, other = _partition(columns)
    parts = [(positions, m, idx) for m, positions, idx in groups] + [(other, None, None)]
    for positions, m, idx in parts:
        if not len(positions):
            continue
        if m is not None:
            if use_device:
                import cupy as cp

                dev = cp.asarray(
                    np.ascontiguousarray(
                        m[:, idx]
                        if not (idx.size and int(idx[-1]) - int(idx[0]) + 1 == idx.size and bool((np.diff(idx) == 1).all()))
                        else m[:, int(idx[0]) : int(idx[-1]) + 1]
                    )
                )
                out[positions] = variance_matrix_device(dev)
            else:
                v = np.empty(m.shape[1], dtype=np.float64)  # Intentional float64: variances
                _variance_matrix_njit(m, m[0].astype(np.float64), v)
                out[positions] = v[idx]
        elif use_device and np.result_type(*[columns[p].dtype for p in positions]) in (
            np.float32,
            # Intentional float64: a dtype the device scan accepts (dispatch, not a cast)
            np.float64,
        ):  # Intentional float64: the dtypes the device variance kernel accepts
            out[positions] = _loose_variances_device(columns, positions)
        else:
            # One contiguous row per column: a row-wise copy, where the (n, k) stack wrote with the row width as the stride (1.2 s for 1000 x 100000). Stacked in blocks of
            # _BLOCK_BYTES like the device route: one stack of every loose column took 6.3 GB at 1000000 rows and tripped the free-memory guard of the 1000000 x 1000 fit.
            n = int(columns[positions[0]].shape[0])
            item = max(int(np.dtype(columns[p].dtype).itemsize) for p in positions)
            col_block = max(1, _BLOCK_BYTES // max(1, n * item))
            for j0 in range(0, len(positions), col_block):
                part = list(positions[j0 : j0 + col_block])
                mat_t = np.stack([np.ascontiguousarray(columns[p]) for p in part], axis=0)
                v = np.empty(mat_t.shape[0], dtype=np.float64)  # Intentional float64: variances
                _variance_rows_njit(mat_t, mat_t[:, 0].astype(np.float64), v)
                out[part] = v
                del mat_t
    return out


def _sweep_inputs(dims: dict) -> tuple:
    """40 float32 columns of ``dims["n_samples"] / 40`` rows, a few with a NaN or a constant."""
    n = max(1000, int(dims["n_samples"]) // _SWEEP_COLS)
    rng = np.random.default_rng(0)
    cols = [rng.standard_normal(n).astype(np.float32) for _ in range(_SWEEP_COLS)]
    cols[3][n // 2] = np.nan
    cols[7][:] = 1.0
    return (cols,)


#: the placements of the data a caller can have: separate host columns (the scan has to bring them to the device), or one device matrix a device-side stage already holds (the device reads it in place; the
#: host has to read it back first). The answer is three small host arrays either way, so the output side is the host.
_SWEEP_RESIDENCIES = [("host", "host"), ("host", "device"), ("device", "host"), ("device", "device")]


def _sweep_place(inputs: tuple, residency: str) -> tuple:
    """The sweep inputs for the placement: the host columns as they are, or one ``(n, b)`` device matrix of them."""
    if residency != "device":
        return inputs
    import cupy as cp

    return (cp.asarray(np.stack(inputs[0], axis=1)),)


def _columns_of(x: Any) -> "list[np.ndarray]":
    """The host columns of a sweep input (a device matrix is read back first: what a host scan costs on device-resident data)."""
    if isinstance(x, list):
        return x
    import cupy as cp

    m = cp.asnumpy(x)
    return [m[:, j] for j in range(m.shape[1])]


def _sweep_host(x: Any, data_out_residency: str = "host") -> np.ndarray:
    """The host scan as one comparable matrix."""
    f, lo, hi = _scan_host(_columns_of(x))
    return np.column_stack([f.astype(np.float64), lo, hi])  # Intentional float64: comparison matrix


def _sweep_device(x: Any, data_out_residency: str = "host") -> np.ndarray:
    """The device scan as one comparable matrix (a device matrix is scanned in place)."""
    f, lo, hi = _scan_device(x) if isinstance(x, list) else scan_matrix_device(x)
    return np.column_stack([f.astype(np.float64), lo, hi])  # Intentional float64: comparison matrix


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="column_scan_backend",
        variant_fns=(_scan_matrix_njit, _scan_column_njit, _scan_device, scan_matrix_device),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=0.0, atol=0.0, residency=True),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        residencies=tuple(_SWEEP_RESIDENCIES),
        salt=_SALT,
        cli_label="column_scan_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for column_scan_backend failed: %s", e)
    _SPEC = None

column_scan_device_chosen = ktc_device_chooser(__name__, "column_scan_backend", env="MLFRAME_COLUMN_SCAN_DEVICE", pairs=True)


def _all_resident(columns: Sequence[np.ndarray], tags: "Sequence[Any] | None") -> bool:
    """Whether the frame store already holds every column on the device (then the device scan reads them in place, nothing crosses the bus). The tuning entry times host columns that must be uploaded, so it
    picks the host for such a call even where the scan of resident columns wins: 500 float32 columns of 30000 rows, 0.39 s on the host against 0.11 s on the device, same verdicts.
    """
    try:
        dt = np.result_type(*[c.dtype for c in columns])
        if dt not in (np.float32, np.float64):  # Intentional float64: the dtypes the device scan accepts
            return False
        return frame_columns(list(columns), dt, None if tags is None else list(tags), lookup_only=True) is not None
    except Exception as exc:  # a failed lookup leaves the choice to the tuning entry
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "column_scan.frame_store_lookup_failed", logging.WARNING, "frame-store lookup for the column scan failed (%s: %s); the tuning entry chooses", type(exc).__name__, exc)
        return False


def scan_columns(columns: Sequence[np.ndarray], tags: "Sequence[Any] | None" = None) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """``(all finite, minimum, maximum)`` of each column of ``columns`` (equal-length 1-D arrays), on the backend the tuning entry chooses; the device falls back to the host on any failure. ``tags`` (see
    :func:`frame_columns`) let the device read the columns of a subsample copy the frame store already holds."""
    if len(columns) == 0:
        z = np.empty(0)
        return np.empty(0, dtype=bool), z, z
    if _all_resident(columns, tags) or column_scan_device_chosen(int(columns[0].shape[0]), len(columns)):
        try:
            return cast("tuple[np.ndarray, np.ndarray, np.ndarray]", _scan_device(columns, tags))
        except Exception as exc:  # no device / out of memory: the host scan answers
            from mlframe.utils.log_throttle import log_throttle

            log_throttle(
                logger, "column_scan_device_failed", logging.WARNING, "device column scan failed (%s: %s); the host scan runs", type(exc).__name__, exc
            )
    return cast("tuple[np.ndarray, np.ndarray, np.ndarray]", _scan_host(columns))


def finite_non_constant(columns: Sequence[np.ndarray], tags: "Sequence[Any] | None" = None) -> np.ndarray:
    """Boolean mask of the columns that are all finite and not constant (``min != max``); ``tags`` as in :func:`scan_columns`."""
    f, lo, hi = scan_columns(columns, tags)
    return cast(np.ndarray, f & (lo != hi))
