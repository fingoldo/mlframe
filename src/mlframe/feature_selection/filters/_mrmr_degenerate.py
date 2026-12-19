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
import pandas as pd
from numba import njit, prange

from ._xxh3_hash import resolve_xxh3_64
from ._fe_usability_signal import _crit_np_dtype
from mlframe.utils.log_throttle import log_throttle
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

# Perfect-collinearity tolerance. |Pearson| within this of 1.0 counts as a perfect
# linear dependence (covers float round-off in an exact 2*x+3 relationship).
_COLLINEAR_TOL = 1e-9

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
            if not np.isfinite(non_nan).all():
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
    if cols and all(c.dtype == dt and c.ndim == 1 for c in cols):
        from ._fast_host_ops import rows_of_columns

        M = rows_of_columns(cols)  # views of one row-major frame matrix: tiled transpose (100000 x 1000 float32: 1.5 s per-column copy)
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


def _column_values(X, name):
    """One column of ``X`` as an ndarray, by the label ``_column_arrays`` yielded for it."""
    if isinstance(X, pd.DataFrame):
        from ._fe_frame_ops import fe_column_values

        return fe_column_values(X, name)
    if hasattr(X, "get_column") and not isinstance(X, np.ndarray):
        return X.get_column(name).to_numpy()
    return np.asarray(X)[:, name]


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


@njit(cache=True, nogil=True)
def _projection_candidates_njit(order, proj, window):
    """``(a, b)`` with ``a < b``: the pairs of columns (``order`` sorted by ``|proj[:, 0]|``) whose projections all agree within ``window``, up to one common sign. The sign is read from the first
    projection; where either first projection is within ``window`` of zero both signs are tried. Counted, then filled."""
    m = order.shape[0]
    q = proj.shape[1]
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
            pa0 = proj[a, 0]
            for t in range(pos + 1, hi):
                b = order[t]
                pb0 = proj[b, 0]
                ambiguous = min(abs(pa0), abs(pb0)) <= window
                prod = pa0 * pb0
                same = ambiguous or prod >= 0.0
                flip = ambiguous or prod <= 0.0
                if same:
                    for r in range(q):
                        if abs(proj[a, r] - proj[b, r]) > window:
                            same = False
                            break
                if flip and not same:
                    for r in range(q):
                        if abs(proj[a, r] + proj[b, r]) > window:
                            flip = False
                            break
                elif same:
                    flip = False
                if same or flip:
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
    """Columns ``j0 .. j1 - 1`` of the row-major ``(n, k)`` float matrix ``M`` (``B`` is the same memory as unsigned integers of its width), one pass over their rows in order: the NaN count,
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


def _scan_float_block(M: np.ndarray) -> "tuple | None":
    """``(n_nan, n_finite, varies, lanes)`` per column of the C-contiguous ``(n, k)`` float32 / double-precision matrix ``M`` (a 1-D array is one column): :func:`_column_scan_njit` over it in place,
    column ranges on the edge-jobs pool. ``None`` for another dtype or layout."""
    A = M.reshape(-1, 1) if M.ndim == 1 else M
    if A.ndim != 2 or A.dtype not in (np.float32, np.float64) or not A.flags.c_contiguous:  # Intentional float64: the two float widths the scan kernel reads
        return None
    from ._edge_pool import map_on_edge_pool

    k = int(A.shape[1])
    bits = A.view(np.uint32 if A.dtype == np.float32 else np.uint64)
    n_nan = np.empty(k, dtype=np.int64)
    n_fin = np.empty(k, dtype=np.int64)
    varies = np.empty(k, dtype=np.bool_)
    lanes = np.empty((k, 2), dtype=np.uint64)
    ranges = [(j, min(k, j + _FUSED_SCAN_COLUMNS)) for j in range(0, k, _FUSED_SCAN_COLUMNS)]
    map_on_edge_pool(lambda r: _column_scan_njit(A, bits, r[0], r[1], n_nan, n_fin, varies, lanes), ranges, min_items=2)
    return n_nan, n_fin, varies, lanes


def _lanes_key(values: np.ndarray):
    """The content key of the fused block scan for one column: the two hash lanes of :func:`_column_scan_njit` over its bit patterns (the same key a block column with the same bytes gets), for
    a 1-D float, integer or boolean column; :func:`_content_key` for any other."""
    arr = np.ascontiguousarray(values)
    if arr.ndim != 1 or arr.dtype.kind not in "fiub" or arr.dtype.itemsize not in (1, 2, 4, 8) or arr.shape[0] == 0:
        return _content_key(values)
    bits = arr.view(np.dtype(f"uint{8 * arr.dtype.itemsize}"))
    vals = bits if arr.dtype.kind == "b" else arr
    lanes = np.empty((1, 2), dtype=np.uint64)
    _column_scan_njit(vals.reshape(-1, 1), bits.reshape(-1, 1), 0, 1, np.empty(1, dtype=np.int64), np.empty(1, dtype=np.int64), np.empty(1, dtype=np.bool_), lanes)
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


#: Columns of a block per task of the fused block scan (:func:`_fused_block_scan`).
_FUSED_SCAN_COLUMNS = 128


def _fused_block_scan(X: Any) -> dict:
    """``{column position: (verdict, content key, finite count)}`` for the columns of a pandas frame (unique names) that sit in a float32 / double-precision numpy block of at least 16 columns, laid out
    row-major: :func:`_column_scan_njit` over the block in place, column ranges on the edge-jobs pool. The verdicts and finite counts are :func:`_scan_one_column`'s; the key is
    :func:`_lanes_key`'s. The per-column scan copied each run of 64 columns out of the row-major matrix and hashed and tested the copies one by one (4.4 s at 100000 x 10000, the block read in
    1.5 s here). Other columns are not in the result."""
    if not isinstance(X, pd.DataFrame) or X.shape[0] == 0 or not X.columns.is_unique:
        return {}
    from ._fe_frame_ops import fe_numpy_blocks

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
                out[j] = (None, (int(lanes[q, 0]), int(lanes[q, 1])), int(n_fin[q]))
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
        except BaseException as exc:  # audit-exempt: broad_except_swallow -- kept and handed to the reader by ``result``, which records the failure on the estimator
            self._out.append(exc)

    def result(self) -> "dict | BaseException":
        """The verdicts (or the exception) once the thread has finished."""
        self._thread.join()
        return self._out[0] if self._out else RuntimeError("the collinearity pass thread ended without a result")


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
    return d["degenerate_columns_"]


def finish_degenerate_column_audit(self: Any) -> None:
    """Wait for a pending collinearity pass and merge it (nothing to do without one): the fit ends with the audit complete, so no thread outlives it."""
    if PENDING_DEGENERATE_KEY in getattr(self, "__dict__", {}):
        resolve_degenerate_columns(self)


def degenerate_verdicts_so_far(self: Any) -> dict:
    """The verdicts recorded so far, without waiting for a pending collinearity pass: complete for ``all_nan``, ``constant`` and ``duplicate_of`` (the pass adds only ``collinear_with``)."""
    return self.__dict__.get("degenerate_columns_") or {}
