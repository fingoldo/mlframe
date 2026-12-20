"""Degenerate-frame robustness audit + diagnostic surface for MRMR.

MRMR already tolerates pathological input columns without crashing (an all-NaN / constant column lands at MI ~ 0 and is silently dropped by the relevance gate;
an exact-duplicate / perfectly-collinear column is dropped by the conditional-MI redundancy gate). What was MISSING is a DIAGNOSTIC SURFACE telling the user
WHICH columns were degenerate and WHY - mirroring the sibling selectors' diagnostic attributes (RFECV's suspicious-column logs, ShapProxied's cluster reports).

``audit_degenerate_columns`` runs a cheap O(p) scan (one variance / NaN check per column + an O(p) hashed-content pass for exact duplicates + a correlation pass
over the numeric columns for perfect collinearity) and returns a dict
``column -> reason`` where reason is one of::

    "all_nan"  - every value is NaN/null
    "constant"  - zero variance (one distinct non-null value)
    "duplicate_of:<col>" - byte-identical to an earlier column
    "collinear_with:<col>"-- |Pearson| == 1 with an earlier numeric column (perfect
                            linear dependence, e.g. 2*x+3)

The scan is PURELY DIAGNOSTIC: it does NOT remove columns or alter which features MRMR selects (the existing relevance / redundancy gates already handle that,
byte -identically). The result is stored on ``MRMR.degenerate_columns_`` after fit so a downstream report / UI can show what the frame contained.

The y-NaN/inf clean ValueError parity with the sibling selectors lives in ``MRMR.fit`` directly (it must raise BEFORE any work); this module only handles the
column-side diagnostic.
"""
from __future__ import annotations

from mlframe.system import host_memory
from typing import Any, Iterator
import logging
import threading
from typing import Callable, Optional

import numpy as np
from mlframe._finite import all_finite
import pandas as pd
from numba import njit, prange

from ._xxh3_hash import resolve_xxh3_64
from ._fe_usability_signal import _crit_np_dtype
from mlframe.utils.log_throttle import log_throttle
from ._oom_retry import oom_resilient, reraise_oom
from ._mrmr_degenerate_collinear import (  # noqa: F401  re-exported: the streamed collinearity pass lives beside the audit
    _COLLINEAR_TOL,
    _candidate_corrs_batch,
    _candidate_corrs_rows,
    _collinear_hits_streaming,
    _column_values,
    _projection_candidates_njit,
    _unit_column,
    _unit_projections,
)

logger = logging.getLogger(__name__)


def _resolve_xxh3_64() -> Optional[Callable]:
    """Return ``xxhash.xxh3_64_intdigest``, or ``None`` when duplicate-column detection must use pandas ``hash_array`` instead."""
    return resolve_xxh3_64(logger, "duplicate-column detection falls back to pandas hash_array")


_xxh3_64: Optional[Callable] = _resolve_xxh3_64()


def _column_arrays(X):
    """Yield (name, values_ndarray) for each column of X (DataFrame / ndarray / polars).

    Returns names as the caller's column labels for a DataFrame, else integer positions.
    """
    if isinstance(X, pd.DataFrame):
        from ._fe_frame_ops import fe_column_values

        for name in X.columns:
            yield name, fe_column_values(X, name)  # a read-only view of the block, without the Series ``X[name]`` built per column
        return
    # polars: one column at a time; X.to_numpy() would materialise the whole frame as one dense array first.
    if hasattr(X, "columns") and hasattr(X, "get_column") and not isinstance(X, np.ndarray):
        try:
            for name in list(X.columns):
                yield name, X.get_column(name).to_numpy()
            return
        except Exception as e:  # nosec B110 - best-effort path
            logger.debug("polars-native per-column extraction failed for degenerate-column audit, falling back to np.asarray: %s", e)
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    for i in range(arr.shape[1]):
        yield i, arr[:, i]


def _is_all_nan(values: np.ndarray) -> bool:
    """True iff every entry is missing (NaN for numeric/complex dtypes, ``pd.isna`` for object dtype); empty arrays are not considered all-NaN."""
    if values.dtype.kind in "fc":
        if values.size and values.ndim == 1 and values[0] == values[0]:
            return False  # a present first entry settles it without a pass and a mask of the whole column
        return bool(values.size) and bool(np.all(np.isnan(values)))
    # object / other: treat None / NaN-like as missing
    try:
        return bool(values.size) and bool(pd.isna(values).all())
    except Exception as e:
        log_throttle(logger, "_mrmr_degenerate._is_all_nan", logging.WARNING, "all-nan check failed for an object-dtype column, treating as not-all-nan: %s", e)
        return False


@njit(cache=True, nogil=True)
def _float_is_constant_kernel(values: np.ndarray) -> bool:
    """One pass with an early exit: ``True`` iff the non-NaN entries are not empty and all equal the first of them (an infinite value equals itself, ``-inf`` and ``+inf`` differ)."""
    first = np.nan
    seen = False
    for i in range(values.shape[0]):
        v = values[i]
        if v != v:
            continue
        if not seen:
            first = v
            seen = True
        elif v != first:
            return False
    return seen


def _is_constant(values: np.ndarray) -> bool:
    """True iff at most one distinct NON-NULL value (zero variance). All-null is handled separately as ``all_nan``; a single non-null distinct value is constant."""
    try:
        if values.dtype.kind == "f":
            # the typical column differs from its first value within a few rows: one compiled pass that stops there, not a mask, a copy and a range of the whole column (6 ms at 100000 rows)
            from ._mrmr_degenerate_ktc import float_is_constant_auto

            return float_is_constant_auto(values)
        if values.dtype.kind in "fc":
            non_nan = values[~np.isnan(values)]
            if non_nan.size == 0:
                return False  # all-nan -> not "constant" (reported as all_nan)
            # np.ptp on an all-+inf (or all--inf) column is inf - inf = nan, so a zero-variance infinite column read as non-constant.
            if not all_finite(non_nan):
                return bool(np.unique(non_nan).size == 1)
            return bool(np.ptp(non_nan) == 0)
        # object / int / bool / datetime
        ser = pd.Series(values)
        nun = ser.nunique(dropna=True)
        return nun <= 1 and not ser.isna().all()
    except Exception as e:
        log_throttle(logger, "_mrmr_degenerate._is_constant", logging.WARNING, "constant-column check failed, treating as not-constant: %s", e)
        return False


def _content_key(values: np.ndarray):
    """A hashable, NaN-aware fingerprint of a column's content for exact-duplicate detection. Two columns fingerprint equal iff they are element-wise identical (NaN
    bit patterns included) - standard IEEE NaN encodings are consistent within one numpy/pandas process, so a raw byte-content hash preserves the same equality
    contract ``pandas.util.hash_array`` gave, without allocating a fresh (n,) hash array + its own ``.tobytes()`` copy per column (measured ~17ms/column on a
    99401-row wellbore-shaped frame -> the #1 self-time line of this whole scan at ~500 raw columns). ``xxh3_64_intdigest`` reads the array's own buffer directly
    (copy-free for C-contiguous arrays - the same technique already used by ``_fe_resident_operands._content_hash``), falling back to pandas' hash_array
    (numeric/object-safe, handles non-contiguous input) when xxhash is unavailable or the fast path errors for any reason.

    USABILITY_B (found while adding coverage): two bit-identical columns
    could previously get DIFFERENT-TYPED keys (xxhash int vs pandas hash_array bytes) whenever their underlying memory layout differed (e.g. ``df['b'] = df['a']``
    can leave one C-contiguous and the other not, depending on pandas' block-manager consolidation) - an int key and a bytes key never compare equal, so the
    duplicate silently went undetected. Force contiguity first (a no-op copy when already contiguous) so the fast path's OWN dtype/contiguity gate always sees the
    same answer for equal content, regardless of the caller's original array layout."""
    arr = np.ascontiguousarray(values)
    if _xxh3_64 is not None and arr.dtype.kind in "fiub" and arr.flags["C_CONTIGUOUS"]:
        try:
            return _xxh3_64(arr)
        except Exception as e:  # nosec B110 - best-effort path, pandas fallback below
            logger.debug("xxh3_64 content-key hashing failed for a column, falling back to pandas hash_array: %s", e)
    try:
        return pd.util.hash_array(arr).tobytes()
    except Exception as e:
        logger.debug("pandas hash_array failed for a column, falling back to raw tobytes content key: %s", e)
        try:
            return arr.tobytes()
        except Exception as e2:
            logger.warning("tobytes content key also failed, column excluded from duplicate detection: %s", e2)
            return None


@njit(parallel=True, cache=True, nogil=True)
def _standardise_rows(M: np.ndarray) -> np.ndarray:
    """Standardise every row of ``M`` in place for the Gram matrix and return the per-row scale: a non-finite value takes the row's finite mean, the row is centred and divided by the root of its
    sum of squares, and a row with no spread (scale 0) is zeroed. One parallel pass per row replaces the finite mask, the mean fill, the centring, the scale and the division, each of which
    was a separate numpy pass over the whole ``(K, n)`` matrix. Sums accumulate in double precision."""
    k, n = M.shape
    stds = np.zeros(k, dtype=np.float64)  # Intentional float64: double-precision accumulator / output buffer: sums and statistics keep full precision
    for r in prange(k):
        s = 0.0
        c = 0
        for i in range(n):
            v = M[r, i]
            if np.isfinite(v):
                s += v
                c += 1
        fill = s / c if c > 0 else 0.0
        t = 0.0
        for i in range(n):
            v = M[r, i]
            if not np.isfinite(v):
                v = fill
            M[r, i] = v
            t += v
        mu = t / n
        q = 0.0
        for i in range(n):
            d = M[r, i] - mu
            M[r, i] = d
            q += d * d
        sd = np.sqrt(q)
        stds[r] = sd
        if sd > 0.0 and np.isfinite(sd):
            for i in range(n):
                M[r, i] = M[r, i] / sd
        else:
            for i in range(n):
                M[r, i] = 0.0
    return stds


@oom_resilient
def _gram_matrix(M: np.ndarray) -> np.ndarray:
    """``M @ M.T`` for the row-standardised candidate block, dispatched to cupy under GPU-strict.

    cProfile on the wellbore-100k GPU-strict fit attributed 43.0s tottime to ``audit_degenerate_columns``'s single call (p~518 raw columns) - entirely this one BLAS
    GEMM, hardcoded to CPU numpy regardless of STRICT mode (this scan is PURELY DIAGNOSTIC, see module docstring, so it never had a GPU twin like the
    selection-critical kernels). Routing through the same ``fe_gpu_strict_enabled`` work-floor gate used elsewhere keeps tiny frames on CPU (upload overhead would
    dominate) and only engages cupy once the GEMM itself is worth the H2D/D2H round trip - the matrix is (p, p), a few MB at most, so the download back is
    negligible next to the O(n*p^2) contraction it replaces."""
    p, n_rows = M.shape
    try:
        from ._fe_gpu_strict import fe_gpu_strict_enabled
        from ._gram_ktc import use_device_gram

        # the strict switch says the fit is on the device path; the product itself goes there only where the swept verdict for its size and element type says it wins
        if not (fe_gpu_strict_enabled(n=n_rows, p=p) and use_device_gram(p, n_rows, M.dtype)):
            return np.asarray(M @ M.T)
    except Exception as e:  # nosec B110 - strict-gate probe failure must never break the diagnostic scan
        logger.debug("gram backend probe failed (%s: %s) -- falling back to CPU GEMM for the diagnostic scan", type(e).__name__, e)
        return np.asarray(M @ M.T)
    try:
        import cupy as cp

        Md = cp.asarray(M)
        return np.asarray(cp.asnumpy(Md @ Md.T))
    except Exception as exc:  # cupy missing / OOM / driver error -> safe CPU fallback
        reraise_oom(exc)
        logger.warning("[degenerate-audit] cupy Gram-matrix backend failed (%s); falling back to numpy.", type(exc).__name__)
        return np.asarray(M @ M.T)


@oom_resilient
def _gram_on_device(X: Any, names: list, n_rows: int) -> "tuple[np.ndarray, np.ndarray] | None":
    """``(corr, good)`` of the columns ``names`` of the pandas frame ``X`` computed on the device from the frame store's columns: the standardisation of ``_standardise_rows`` (a non-finite value takes the
    row's finite mean, the row is centred and divided by the root of its sum of squares, a row with no spread is zeroed, sums in double precision) and the GEMM of ``_gram_matrix``, so the ``(K, n)``
    matrix is neither built on the host nor uploaded. ``None`` when the store does not hold the columns or the device declines (the host path builds the matrix).
    """
    if not isinstance(X, pd.DataFrame):
        return None
    try:
        from ._fe_gpu_strict import fe_gpu_strict_enabled

        if not fe_gpu_strict_enabled(n=n_rows, p=len(names)):
            return None
        import cupy as cp

        from ._fe_frame_device_store import frame_matrix

        dev = frame_matrix(X, names, _crit_np_dtype())
        if dev is None:
            return None
        return _gram_of_device_matrix(cp, dev, n_rows)
    except (
        Exception
    ) as exc:  # cupy missing / OOM / driver error: the host builds the matrix  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        reraise_oom(exc)
        logger.debug("[degenerate-audit] device Gram matrix not used (%s: %s)", type(exc).__name__, exc)
        return None


def _gram_of_device_matrix(cp: Any, dev: Any, n_rows: int) -> "tuple[np.ndarray, np.ndarray] | None":
    """``(corr, good)`` of the columns of the ``(n, k)`` device matrix ``dev`` (the standardisation and the GEMM of :func:`_gram_on_device`); ``None`` when the standardised copy does not fit the room."""
    try:
        from ._device_budget import fits

        k = int(dev.shape[1])
        if not fits(cp, k * n_rows * int(dev.dtype.itemsize) + k * k * int(dev.dtype.itemsize) + (64 << 20)):
            return None
        # Intentional float64: unit columns are standardised from double moments; dtype dispatch
        if dev.dtype in (cp.float32, cp.float64) and bool(cp.isfinite(dev).all()):
            return _gram_of_finite_device_matrix(cp, dev, n_rows)
        std = cp.empty((k, n_rows), dtype=dev.dtype)
        good = cp.empty(k, dtype=bool)
        block = max(1, (64 << 20) // (8 * max(1, n_rows)))  # rows per pass: the double-precision temporaries stay within a few 64 MB
        for r0 in range(0, k, block):
            r1 = min(k, r0 + block)
            x = dev[:, r0:r1].T.astype(cp.float64)  # Intentional float64: sums and the centred values in double precision, as the host pass
            finite = cp.isfinite(x)
            cnt = finite.sum(axis=1)
            fill = cp.where(cnt > 0, cp.where(finite, x, 0.0).sum(axis=1) / cp.maximum(cnt, 1), 0.0)
            x = cp.where(finite, x, fill[:, None])
            x -= x.mean(axis=1, keepdims=True)
            sd = cp.sqrt((x * x).sum(axis=1))
            ok = sd > 0.0
            x = cp.where((ok & cp.isfinite(sd))[:, None], x / cp.where(ok, sd, 1.0)[:, None], 0.0)
            std[r0:r1] = x.astype(dev.dtype)
            good[r0:r1] = ok
            del x, finite
        del dev
        return np.asarray(cp.asnumpy(std @ std.T)), cp.asnumpy(good)
    except (
        Exception
    ) as exc:  # OOM / driver error: the host builds the matrix  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        reraise_oom(exc)
        logger.debug("[degenerate-audit] device Gram matrix not used (%s: %s)", type(exc).__name__, exc)
        return None


_UNIT_COLUMNS: dict = {}  # dtype name -> the unit-column ElementwiseKernel
_UNIT_COLUMNS_LOCK = threading.Lock()


def _gram_of_finite_device_matrix(cp: Any, dev: Any, n_rows: int) -> "tuple[np.ndarray, np.ndarray]":
    """``(corr, good)`` of a finite ``(n, k)`` device matrix: the column means and standard deviations in double from one fused pass, each value centred and scaled to a unit column in double and
    written in the matrix dtype (the rounding of the fill-and-standardise path), and one GEMM of the unit columns (a chain of about ten double-precision passes per 64 MB slice before: 0.31 s of a
    100000 x 500 audit)."""
    from ._column_moments_fused_gpu import column_moments

    # Intentional float64: unit columns are standardised from double moments; dtype dispatch
    real = "float32" if dev.dtype == cp.float32 else "float64"
    with _UNIT_COLUMNS_LOCK:
        kern = _UNIT_COLUMNS.get(real)
        if kern is None:
            kern = _UNIT_COLUMNS[real] = cp.ElementwiseKernel(
                # Intentional float64: unit columns are standardised from double moments; dtype dispatch
                f"{real} x, raw float64 mean, raw float64 inv, int32 k",
                f"{real} u",
                "u = (((double)x - mean[i % k]) * inv[i % k])",
                f"mlframe_degenerate_unit_columns_{real}",
            )
    dev = cp.ascontiguousarray(dev)
    k = int(dev.shape[1])
    mean, sd, _mn, _mx = column_moments(cp, dev)
    norm = sd * float(np.sqrt(n_rows))  # the root of the column's centred sum of squares
    good = norm > 0.0
    inv = cp.where(good, 1.0 / cp.where(good, norm, 1.0), 0.0)  # a column without spread is zeroed
    unit = kern(dev, mean, inv, np.int32(k))
    return np.asarray(cp.asnumpy(unit.T @ unit)), cp.asnumpy(good)


def _gram_and_good_host(X: Any, names: list, n_rows: int) -> "tuple[np.ndarray, np.ndarray]":
    """``(correlation matrix, well-defined flags)`` of the columns ``names`` from the row-major host matrix."""
    dt = np.dtype(_crit_np_dtype())
    cols = [np.asarray(_column_values(X, name)) for name in names]
    if cols and all(c.ndim == 1 and c.dtype.kind in "fiub" for c in cols):
        from ._fast_host_ops import rows_of_columns

        # views of one row-major frame matrix: tiled transpose, cast to the float dtype as copied (100000 x 1000 float32: 1.5 s per-column copy)
        M = rows_of_columns(cols, dtype=dt)
    else:
        M = np.empty((len(names), n_rows), dtype=dt)
        for k, c in enumerate(cols):
            M[k, :] = c  # casts into the row; no separate dtype copy of the column
    del cols
    # standardised by one parallel pass per row; zero-variance columns (shouldn't reach here - caught as constant) get scale 0 and are zeroed, so they cannot spuriously read |corr|=1
    good = _standardise_rows(M) > 0
    return _gram_matrix(M), good  # unit-norm rows -> Gram matrix == correlation matrix


_COLLINEARITY_PASS_MAX_COLS = 4000
# The collinearity pass builds one (K, n) float64 matrix; above this many bytes the diagnostic pass is skipped rather than allocated.
_COLLINEARITY_PASS_MAX_BYTES = 2 * 1024**3


def _flag_collinear(names: list, good: Any, hits_of: Any, degenerate: dict) -> None:
    """Flag each column ``j`` as ``collinear_with:<earliest i>`` where ``hits_of(j)`` lists, ascending, the earlier columns it is perfectly correlated with; a reference column must itself be
    well defined and not already flagged (the columns are walked in order, so an earlier verdict is already in ``degenerate``)."""
    for j in range(len(names)):
        if not good[j]:
            continue
        for i in hits_of(j):
            if good[i] and names[i] not in degenerate:
                degenerate[names[j]] = f"collinear_with:{names[i]}"
                break


@njit(cache=True, nogil=True)
def _finite_count_njit(values: np.ndarray) -> int:
    """Number of finite entries of a 1-D float column in one pass without the boolean mask ``np.isfinite`` builds; nogil so the scan pool counts columns in parallel."""
    n = 0
    for i in range(values.size):
        v = values[i]
        if v - v == 0.0:
            n += 1
    return n


_H_P1 = np.uint64(0x9E3779B185EBCA87)
_H_P2 = np.uint64(0xC2B2AE3D27D4EB4F)
_H_P5 = np.uint64(0x27D4EB2F165667C5)


@njit(cache=True, nogil=True)
def _column_scan_njit(M, B, j0, j1, n_nan, n_fin, varies, lanes):
    """The reference form of :func:`_column_scan_branchfree_njit` (which the scans call), kept for the equality test. Columns ``j0 .. j1 - 1`` of the row-major ``(n, k)`` float matrix ``M`` (``B`` is the same memory as unsigned integers of its width), one pass over their rows in order: the NaN count,
    the finite count, whether a non-NaN value differs from the first one (as floats: ``-0.0 == 0.0``, an infinity equals itself), and two 64-bit hash lanes of the bit patterns."""
    n = M.shape[0]
    w = j1 - j0
    first = np.zeros(w)
    seen = np.zeros(w, dtype=np.bool_)
    var = np.zeros(w, dtype=np.bool_)
    cn = np.zeros(w, dtype=np.int64)
    cf = np.zeros(w, dtype=np.int64)
    a = np.empty(w, dtype=np.uint64)
    b = np.empty(w, dtype=np.uint64)
    for q in range(w):
        a[q] = _H_P5
        b[q] = _H_P1
    # rows in order, the columns of the range across each row with their state in arrays: 128 independent hash chains a row. Rejected: row tiles of 64 with each column's state in
    # registers (83 ms against 63 ms for 128 columns x 100000 rows), latency-bound on the multiply chain of one column
    for i in range(n):
        for q in range(w):
            x = M[i, j0 + q]
            if x != x:
                cn[q] += 1
            else:
                if x - x == 0.0:
                    cf[q] += 1
                if not seen[q]:
                    first[q] = x
                    seen[q] = True
                elif x != first[q]:
                    var[q] = True
            u = np.uint64(B[i, j0 + q])
            ta = a[q] + u * _H_P2
            a[q] = ((ta << np.uint64(31)) | (ta >> np.uint64(33))) * _H_P1
            tb = b[q] ^ (u * _H_P1)
            b[q] = ((tb << np.uint64(27)) | (tb >> np.uint64(37))) * _H_P2 + _H_P5
    for q in range(w):
        n_nan[j0 + q] = cn[q]
        n_fin[j0 + q] = cf[q]
        varies[j0 + q] = var[q]
        lanes[j0 + q, 0] = a[q]
        lanes[j0 + q, 1] = b[q]


@njit(cache=True, nogil=True)
def _column_scan_branchfree_njit(M, B, j0, j1, n_nan, n_fin, varies, lanes):
    """:func:`_column_scan_njit` with the same outputs (bit for bit, the same hash lanes) and no branch per element: each column's first non-NaN value is found up front, so the counts and
    the ``varies`` flag are adds and ORs the compiler vectorises across the row. 100000 x 1024 float32: 265 against 506 ms on one thread, 69 against 119 ms on the edge pool. The hash
    lanes are the rest (168 ms without them); their two 64-bit chains stay, a key collision would drop a column as a duplicate."""
    n = M.shape[0]
    w = j1 - j0
    first = np.empty(w, dtype=M.dtype)
    if n > 0:
        for q in range(w):
            i = 0
            while i < n - 1 and M[i, j0 + q] != M[i, j0 + q]:
                i += 1
            first[q] = M[i, j0 + q]  # NaN only for an all-NaN column, which no value then differs from
    var = np.zeros(w, dtype=np.uint8)
    cn = np.zeros(w, dtype=np.int64)
    cf = np.zeros(w, dtype=np.int64)
    a = np.empty(w, dtype=np.uint64)
    b = np.empty(w, dtype=np.uint64)
    for q in range(w):
        a[q] = _H_P5
        b[q] = _H_P1
    for i in range(n):
        row = M[i, j0:j1]
        brow = B[i, j0:j1]
        for q in range(w):
            x = row[q]
            nan = x != x
            cn[q] += nan
            cf[q] += (x - x) == 0.0
            var[q] |= (not nan) & (x != first[q])
            u = np.uint64(brow[q])
            ta = a[q] + u * _H_P2
            a[q] = ((ta << np.uint64(31)) | (ta >> np.uint64(33))) * _H_P1
            tb = b[q] ^ (u * _H_P1)
            b[q] = ((tb << np.uint64(27)) | (tb >> np.uint64(37))) * _H_P2 + _H_P5
    for q in range(w):
        n_nan[j0 + q] = cn[q]
        n_fin[j0 + q] = cf[q]
        varies[j0 + q] = var[q] != 0
        lanes[j0 + q, 0] = a[q]
        lanes[j0 + q, 1] = b[q]


def _scan_float_block(M: np.ndarray) -> "tuple | None":
    """``(n_nan, n_finite, varies, lanes)`` per column of the row- or column-major ``(n, k)`` float32 / double-precision matrix ``M`` (a 1-D array is one column): the shared column scan
    (``_frame_column_scan.matrix_scan``, recorded for the fit: the inf check and the full content hash read the same pass), ``lanes`` its ``(k, 4)`` digest lanes. The column ranges of
    :func:`_column_scan_branchfree_njit` on the edge pool read 4 GB in 0.71 s at 100000 x 10000 (each range walked every row for a 512-byte piece); the scan's row blocks take 0.2 s.
    ``None`` for another dtype or layout."""
    A = M.reshape(-1, 1) if M.ndim == 1 else M
    if A.ndim != 2 or A.dtype not in (np.float32, np.float64):  # Intentional float64: the two float widths the scan reads
        return None
    from ._frame_column_scan import matrix_scan

    got = matrix_scan(A)
    return None if got is None else (got.n_nan, got.n_fin, got.varies, got.lanes)


def _lanes_key(values: np.ndarray):
    """The content key of the fused block scan for one column: a float32 / double-precision column's digest lanes from the shared column scan (the key a block column with the same bytes
    gets), the two hash lanes of :func:`_column_scan_branchfree_njit` over the bit patterns of an integer or boolean column, and :func:`_content_key` for
    any other."""
    arr = np.ascontiguousarray(values)
    if arr.ndim == 1 and arr.shape[0] and arr.dtype in (np.float32, np.float64):  # Intentional float64: the two float widths the scan reads
        from ._frame_column_scan import lanes_key, scan_column

        got = scan_column(arr)
        if got is not None:
            return lanes_key(got.lanes[0])
    if arr.ndim != 1 or arr.dtype.kind not in "fiub" or arr.dtype.itemsize not in (1, 2, 4, 8) or arr.shape[0] == 0:
        return _content_key(values)
    bits = arr.view(np.dtype(f"uint{8 * arr.dtype.itemsize}"))
    vals = bits if arr.dtype.kind == "b" else arr
    lanes = np.empty((1, 2), dtype=np.uint64)
    _column_scan_branchfree_njit(vals.reshape(-1, 1), bits.reshape(-1, 1), 0, 1, np.empty(1, dtype=np.int64), np.empty(1, dtype=np.int64), np.empty(1, dtype=np.bool_), lanes)
    return int(lanes[0, 0]), int(lanes[0, 1])


def _scan_one_column(item: tuple, key_of: "Callable[[np.ndarray], Any] | None" = None) -> tuple:
    """``(name, values, verdict, content key, finite count)`` of one column: ``verdict`` is ``"all_nan"`` / ``"constant"`` or ``None``; the finite count is -1 for a non-numeric column.
    ``key_of`` makes the content key (:func:`_content_key` when not given; :func:`_lanes_key` beside the fused block scan, whose keys it must match)."""
    name, values = item
    if _is_all_nan(values):
        return name, values, "all_nan", None, -1
    if _is_constant(values):
        return name, values, "constant", None, -1
    key = (key_of or _content_key)(values)
    n_finite = -1
    if values.dtype.kind in "fiu":
        n_finite = (_finite_count_njit(values) if values.ndim == 1 else int(np.isfinite(values).sum())) if values.dtype.kind == "f" else int(values.shape[0])
    return name, values, None, key, n_finite


_SCAN_CHUNK_COLUMNS = 64


def _contiguous_chunk(chunk: list) -> list:
    """The ``(name, values)`` items of a chunk with each column of one float dtype and length as a row of ONE contiguous block (the tiled transpose of ``rows_of_columns`` for columns that are views of a frame
    matrix): the scan makes several passes over every column and each pass over a strided column costs a cache line an element (7 ms for 500000 rows; 17 s of the audit's 50 at 500000 x 1000 on 8 threads
    that share one memory system). The block is the chunk's own, so nothing outlives it but the shape the caller keeps."""
    if len(chunk) < 16:
        return chunk
    arrays = [v for _name, v in chunk]
    first = arrays[0]
    if not all(isinstance(a, np.ndarray) and a.ndim == 1 and a.dtype == first.dtype and a.shape == first.shape and a.dtype.kind == "f" for a in arrays):
        return chunk
    if all(a.flags.c_contiguous for a in arrays):
        return chunk
    from ._fast_host_ops import rows_of_columns

    block = rows_of_columns(arrays)
    return [(name, block[i]) for i, (name, _v) in enumerate(chunk)]


def _scan_columns(columns: Any, key_of: "Callable[[np.ndarray], Any] | None" = None) -> "Iterator[tuple]":
    """:func:`_scan_one_column` of every column, in column order; the columns are independent reductions that release the GIL, so each chunk of ``_SCAN_CHUNK_COLUMNS`` columns is scanned on the edge-jobs pool
    (the serial scan was 12 s of a 100000 x 1000 fit's start). Chunks keep the memory of a column-at-a-time source (polars copies each column on extraction) bounded.
    """
    from functools import partial
    from itertools import islice

    from ._edge_pool import map_on_edge_pool

    it = iter(columns)
    while True:
        chunk = list(islice(it, _SCAN_CHUNK_COLUMNS))
        if not chunk:
            return
        one = _scan_one_column if key_of is None else partial(_scan_one_column, key_of=key_of)
        yield from map_on_edge_pool(one, _contiguous_chunk(chunk), min_items=16)


def _fused_block_scan(X: Any) -> dict:
    """``{column position: (verdict, content key, finite count)}`` for the columns of a pandas frame (unique names) that sit in a float32 / double-precision numpy block of at least 16 columns, row- or
    column-major: one shared column scan of the block (:func:`_scan_float_block`). The verdicts and finite counts are :func:`_scan_one_column`'s; the key is
    :func:`_lanes_key`'s. The per-column scan copied each run of 64 columns out of the row-major matrix and hashed and tested the copies one by one (4.4 s at 100000 x 10000, the block read in
    1.5 s here). Other columns are not in the result."""
    if not isinstance(X, pd.DataFrame) or X.shape[0] == 0 or not X.columns.is_unique:
        return {}
    from ._fe_frame_ops import fe_numpy_blocks
    from ._frame_column_scan import lanes_key

    out: dict = {}
    for locs, M in fe_numpy_blocks(X) or ():
        if len(locs) < 16:
            continue
        got = _scan_float_block(M)
        if got is None:
            continue
        n = M.shape[0]
        n_nan, n_fin, varies, lanes = got
        for q, j in enumerate(locs.tolist()):
            if n_nan[q] == n:
                out[j] = ("all_nan", None, -1)
            elif not varies[q]:
                out[j] = ("constant", None, -1)
            else:
                out[j] = (None, lanes_key(lanes[q]), int(n_fin[q]))
    return out


def _scan_items(X: Any) -> "Iterator[tuple]":
    """``(name, verdict, content key, finite count, length)`` of every column of ``X`` in column order: the fused block scan for the columns of wide float blocks, the per-column scan for the rest
    (with the fused scan's keys, so a column outside a block still matches its byte-identical copy inside one)."""
    fused = _fused_block_scan(X)
    if not fused:
        for item in _scan_columns(_column_arrays(X)):
            yield item[0], item[2], item[3], item[4], int(item[1].shape[0])
        return
    from ._fe_frame_ops import fe_column_values

    n = int(X.shape[0])
    names = list(X.columns)
    rest = _scan_columns(((names[j], fe_column_values(X, names[j])) for j in range(len(names)) if j not in fused), key_of=_lanes_key)
    for j, name in enumerate(names):
        if j in fused:
            verdict, key, n_finite = fused[j]
            yield name, verdict, key, n_finite, n
        else:
            item = next(rest)
            yield item[0], item[2], item[3], item[4], int(item[1].shape[0])


def audit_degenerate_columns(X: Any, max_collinearity_cols: int = _COLLINEARITY_PASS_MAX_COLS, max_collinearity_bytes: "int | None" = None) -> dict:
    """Cheap O(p) degenerate-column scan. Returns ``{column: reason}``: :func:`_audit_degenerate_columns_split` with its streamed collinearity pass run here."""
    degenerate, streamed = _audit_degenerate_columns_split(X, max_collinearity_cols, max_collinearity_bytes)
    if streamed is not None:
        degenerate.update(streamed())
    return degenerate


def _audit_degenerate_columns_split(X: Any, max_collinearity_cols: int = _COLLINEARITY_PASS_MAX_COLS, max_collinearity_bytes: "int | None" = None) -> "tuple[dict, Callable[[], dict] | None]":
    """The degenerate-column scan as ``(verdicts, streamed)``: ``streamed`` is ``None``, or the streamed collinearity pass still to run, which returns the ``collinear_with`` verdicts
    to append to ``verdicts`` in order (the pass only flags live columns, none of which has a verdict yet, so it reads nothing ``verdicts`` holds and the merged dict is the one-pass result).

    Order of precedence per column: all_nan > constant > duplicate_of > collinear_with. A column flagged for an earlier reason is NOT also tested for a later one
    (an all-NaN column is reported as ``all_nan``, never as a duplicate of another all-NaN column). Duplicate / collinear are reported relative to the FIRST
    (earliest) matching column.

    ``max_collinearity_cols``: the O(p) all_nan/constant/ duplicate checks above always run regardless of width, but the collinearity pass below allocates a dense
    ``(p, n)`` Gram-matrix input - unbounded on a genuinely wide raw frame (tens of thousands of columns), a multi-GB-to-tens-of-GB allocation purely for a PURELY
    DIAGNOSTIC scan that never influences selection. Above this many numeric candidate columns, the collinearity pass is skipped (``collinear_with`` reasons simply
    won't be reported that fit; all_nan/constant/duplicate still are).
    """
    if max_collinearity_bytes is None:
        # the dense pass holds the (K, n) matrix and the BLAS call takes about as much again: the share of the free RAM it may use is a tenth, so a frame that does not fit
        # that streams (the random-projection pass) instead of allocating (1085 MB of growth for a 400 MB frame at a million rows x 100 columns)
        max_collinearity_bytes = _COLLINEARITY_PASS_MAX_BYTES
        try:
            max_collinearity_bytes = min(max_collinearity_bytes, host_memory()[0] // 10)
        except Exception as exc:  # no psutil: the fixed cap decides
            logger.debug("degenerate audit: free-memory probe failed (%s); using the fixed %d byte cap", exc, max_collinearity_bytes)
    degenerate: dict = {}
    seen_content: dict = {}  # content_key -> first column name
    numeric_cols: list = []  # names of numeric candidates for the collinearity pass; values are re-read from X when the matrix is filled
    n_rows = 0
    from ._mrmr_degenerate_scan_gpu import device_audit

    # the device scan (one fused pass over the frame store's matrix) when the frame is one float dtype and STRICT GPU mode is on for its shape; the host scan otherwise
    dev_scan = device_audit(X, _crit_np_dtype())
    if dev_scan is not None:
        degenerate, numeric_cols, n_rows, dev_matrix = dev_scan
        dev_names = list(X.columns)

    # only the scalars are kept: a column is a view of its chunk's contiguous block, and holding the last one would keep that block alive while the next chunk's is built
    for name, verdict, key, n_finite, length in (() if dev_scan is not None else _scan_items(X)):
        if verdict is not None:
            degenerate[name] = verdict
            continue
        if key is not None:
            if key in seen_content:
                degenerate[name] = f"duplicate_of:{seen_content[key]}"
                continue
            seen_content[key] = name
        # collect for the collinearity pass (numeric, non-degenerate only)
        if n_finite >= 2:
            numeric_cols.append(name)
            n_rows = length

    # Perfect-collinearity pass - VECTORISED so the whole correlation matrix is one BLAS GEMM (O(n*p^2) in optimised C) instead of a Python O(p^2) loop of np.corrcoef
    # calls (which on p=200 / n=20k cost ~8 s; the GEMM is ~tens of ms). NaNs are filled with the per-column mean (so they contribute zero deviation) - exact for an
    # honest
    # complete linear relationship, which is the only case |corr| reaches 1.0. Only the
    # numeric, non-degenerate columns participate; the first column of each collinear group is the reference.
    live = [n for n in numeric_cols if n not in degenerate]
    gram_bytes = len(live) * n_rows * np.dtype(_crit_np_dtype()).itemsize
    got = None
    if 2 <= len(live) <= max_collinearity_cols:
        # the device Gram matrix holds no host matrix, so the host-memory cap below does not apply to it (that cap sent a 100000 x 500 audit to the streamed host pass, 10 s cold, when free RAM was low)
        if dev_scan is not None:
            import cupy as cp

            pos = {nm: j for j, nm in enumerate(dev_names)}
            idx = [pos[nm] for nm in live]
            got = _gram_of_device_matrix(cp, dev_matrix if len(idx) == dev_matrix.shape[1] else dev_matrix[:, cp.asarray(idx)], n_rows)
        else:
            got = _gram_on_device(X, live, n_rows)
    if dev_scan is not None:
        del dev_matrix, dev_scan
    if got is None and len(live) >= 2 and (len(live) > max_collinearity_cols or gram_bytes > max_collinearity_bytes):
        # Too wide for the dense Gram matrix (max_collinearity_cols / max_collinearity_bytes): the pass does not stop, it streams. A column that is a +-linear copy of another is the same unit-norm
        # vector up to its sign, so random projections find the candidates in O(p * n) and an exact dot product confirms them; no (p, n) matrix and no p x p Gram matrix is held.
        logger.info(
            "mrmr degenerate-column audit: the collinearity pass streams (%d numeric candidate columns, a %.1f GiB matrix; limits %d columns, %.1f GiB) instead of building the Gram matrix.",
            len(live), gram_bytes / 1024**3, max_collinearity_cols, max_collinearity_bytes / 1024**3,
        )
        # the tolerance of the Gram branch: an exact linear copy reads |corr| = 1 within the rounding of the criterion dtype
        stream_tol = max(_COLLINEAR_TOL, 4.0 * float(np.finfo(_crit_np_dtype()).eps) * float(np.sqrt(n_rows)))

        def _streamed() -> dict:
            """The ``collinear_with`` verdicts of the live columns."""
            good_stream, hits_stream = _collinear_hits_streaming(X, live, n_rows, stream_tol)
            found: dict = {}
            _flag_collinear(live, good_stream, lambda j: hits_stream.get(j, ()), found)
            return found

        return degenerate, _streamed
    elif len(live) >= 2:
        names = live
        # ROW-major (K, n_rows), not (n_rows, K): writing ``M[k, :] = col`` fills a CONTIGUOUS row, while the previous ``M[:, k] = col`` wrote a column of a C-order
        # (n_rows, K) array - every element strided by K*8 bytes, the classic column-into-row-major antipattern (measured ~13ms/column on a 99401x~500 wellbore-shaped
        # frame, 15% of this whole scan's wall). The GEMM below is transposed to match (``M @ M.T`` instead of ``M.T @ M``) - same Gram matrix, same BLAS call, just the
        # operand layout that lets each per-column write stay contiguous.
        corr, good = got if got is not None else _gram_and_good_host(X, names, n_rows)
        np.fill_diagonal(corr, 0.0)
        abs_corr = np.abs(corr)
        # the Gram matrix carries the rounding of the dtype it was accumulated in: an exact linear duplicate reads |corr| = 1 within about eps * sqrt(n), so the tolerance is the
        # float64 contract 1e-9 or that bound, whichever is larger (a float32 matrix cannot resolve 1e-9)
        collinear_tol = max(_COLLINEAR_TOL, 4.0 * float(np.finfo(_crit_np_dtype()).eps) * float(np.sqrt(n_rows)))
        _flag_collinear(names, good, lambda j: np.where(np.abs(abs_corr[j, :j] - 1.0) <= collinear_tol)[0], degenerate)

    return degenerate, None


#: ``MRMR.__dict__`` key of the streamed collinearity pass still running beside the fit (see :func:`record_degenerate_column_audit`).
PENDING_DEGENERATE_KEY = "_degenerate_audit_pending_"


class _PendingCollinearPass:
    """The streamed collinearity pass of one audit on its own thread: :meth:`result` waits for it and returns its verdicts, or the exception it raised."""

    def __init__(self, streamed: "Callable[[], dict]") -> None:
        import contextvars

        self._out: list = []
        ctx = contextvars.copy_context()  # the fit's context variables, as the inline pass saw them
        self._thread = threading.Thread(target=ctx.run, args=(self._run, streamed), name="mrmr_degenerate_collinear", daemon=True)
        self._thread.start()

    def _run(self, streamed: "Callable[[], dict]") -> None:
        """Runs the pass and keeps its verdicts or its exception."""
        try:
            self._out.append(streamed())
        except Exception as exc:  # audit-exempt: broad_except_swallow -- kept and handed to the reader by ``result``, which records the failure on the estimator
            logger.debug("degenerate audit: the streamed collinearity pass failed (%r); handed to the reader", exc)
            self._out.append(exc)

    def result(self) -> "dict | BaseException":
        """The verdicts (or the exception) once the thread has finished."""
        if self._thread is not None:
            self._thread.join()
        return self._out[0] if self._out else RuntimeError("the collinearity pass thread ended without a result")

    def __getstate__(self) -> dict:
        """A pickle waits for the pass and keeps its outcome, not the thread (an estimator pickled while the pass runs is restored with the finished verdicts)."""
        return {"_out": [self.result()], "_thread": None}

    def __setstate__(self, state: dict) -> None:
        """Restore a finished pass: :meth:`result` returns the kept outcome without a thread to wait for."""
        self.__dict__.update(state)


def _background_collinear_pass() -> bool:
    """Whether the streamed collinearity pass runs beside the fit (``MLFRAME_DEGENERATE_AUDIT_BACKGROUND=0`` runs it inline, before the fit goes on)."""
    import os

    return os.environ.get("MLFRAME_DEGENERATE_AUDIT_BACKGROUND", "1").strip() != "0"


def record_degenerate_column_audit(self: Any, X: Any) -> None:
    """Record the degenerate-column diagnostic on ``self``, and whether the audit itself managed to run.

    Lives here rather than on the class so ``_mrmr_class`` stays inside its LOC ceiling. The audit is diagnostic only: it removes no
    column and changes no selection, so a failure inside it must never break a fit that would otherwise succeed. What the failure must
    NOT do is look like a clean result, which is why the flag is recorded alongside the (empty) mapping.

    The streamed collinearity pass of a wide frame (5.9 s of a 100000 x 10000 fit's start, the fit waiting on it) runs on its own thread beside the fit: the scan's verdicts are recorded
    at once, and the first read of ``degenerate_columns_`` (or the end of the fit, :func:`finish_degenerate_column_audit`) waits for the pass and appends its ``collinear_with`` verdicts.
    The fit's only earlier reader takes the constant / all-NaN verdicts (:func:`degenerate_verdicts_so_far`), which the pass never adds.

    Args:
        self: the estimator the results are recorded on.
        X: the input frame the audit scans.
    """
    from ._fe_gpu_strict import auto_fit_shape_unless_set

    shape = getattr(X, "shape", None)
    try:
        # the audit runs before the fit records its shape, so the AUTO STRICT gate is given the frame's own (else the device scan never ran on an unforced fit)
        with auto_fit_shape_unless_set(int(shape[0]) if shape else None, int(shape[1]) if shape is not None and len(shape) > 1 else None):
            degenerate, streamed = _audit_degenerate_columns_split(X, _COLLINEARITY_PASS_MAX_COLS)  # read when called, so a test can lower it
            if streamed is not None and not _background_collinear_pass():
                degenerate.update(streamed())
                streamed = None
        self.degenerate_columns_ = degenerate
        self.degenerate_audit_failed_ = False
    except Exception as exc:
        # WARNING, not DEBUG: an empty mapping alone cannot be told apart from "audited, found nothing", which is the answer a reader
        # most wants, and the flag below is only useful to someone who already knows to look for it.
        logger.warning("mrmr: degenerate-column audit failed, so degenerate_columns_ is empty for lack of a result: %r", exc, exc_info=True)
        self.degenerate_columns_ = {}
        self.degenerate_audit_failed_ = True
        return
    if streamed is not None:
        self.__dict__[PENDING_DEGENERATE_KEY] = _PendingCollinearPass(streamed)


def resolve_degenerate_columns(self: Any) -> dict:
    """``degenerate_columns_`` with a pending collinearity pass waited for and merged (``AttributeError`` on an estimator that has none, as an unfitted one reads)."""
    d = self.__dict__
    pending = d.pop(PENDING_DEGENERATE_KEY, None)
    if pending is not None:
        got = pending.result()
        if isinstance(got, BaseException):
            # as an inline audit failure: logged and flagged, never raised, since the diagnostic must not fail the fit
            logger.warning("mrmr: the degenerate-column collinearity pass failed, so degenerate_columns_ holds no collinear_with verdicts: %r", got, exc_info=got)
            d["degenerate_audit_failed_"] = True
        else:
            d.setdefault("degenerate_columns_", {}).update(got)
    if "degenerate_columns_" not in d:
        raise AttributeError("degenerate_columns_")
    out: dict = d["degenerate_columns_"]
    return out


def finish_degenerate_column_audit(self: Any) -> None:
    """Wait for a pending collinearity pass and merge it (nothing to do without one): the fit ends with the audit complete, so no thread outlives it."""
    if PENDING_DEGENERATE_KEY in getattr(self, "__dict__", {}):
        resolve_degenerate_columns(self)


def degenerate_verdicts_so_far(self: Any) -> dict:
    """The verdicts recorded so far, without waiting for a pending collinearity pass: complete for ``all_nan``, ``constant`` and ``duplicate_of`` (the pass adds only ``collinear_with``)."""
    return self.__dict__.get("degenerate_columns_") or {}
