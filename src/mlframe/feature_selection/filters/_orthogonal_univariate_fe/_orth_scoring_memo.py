"""Fit-scoped memoization for cross-family raw-column MI baselines + dense correlation-matrix builds.

Several independent opt-in orthogonal-FE scorer layers (total-correlation, routing, adaptive-degree,
cluster-basis, diff-basis, adaptive-arity) each independently compute a full raw-column MI(x; y) batch
and/or a dense NaN-mean-filled Pearson |corr| matrix over the SAME numeric-column universe whenever the
caller leaves ``cols=None`` (the common default) - a "kitchen sink" MRMR config stacking 2+ of these layers otherwise repeats the identical O(n*p) MI batch /
O(p^2*n) corrcoef pass once per layer within ONE ``MRMR.fit()`` call.

Mirrors ``dedup_collinear_memo_scope()`` in ``_orth_dedup.py`` / ``heavy_tail_memo_scope()`` in ``hermite_fe._hermite_robust``: a process-wide cache behind a
counted scope, OFF by default (``None``), enabled for the scope of one ``MRMR.fit()`` via :func:`orth_scoring_memo_scope`. Every helper here is a pure
passthrough (identical result, same underlying call) when no scope is active, so behavior outside an active scope is byte-for-byte unchanged.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import weakref
from typing import Any, Callable, Iterator, Optional, Sequence, cast

import numpy as np
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
import pandas as pd
from numpy.typing import DTypeLike

logger = logging.getLogger(__name__)

# One table for the process, entered by a counted scope: the families run on the stage and pool threads, where a per-thread table (as this was) is never the one the scope's
# owner made.
_SCORING_MEMO: dict = {"cache": None, "depth": 0}
_SCORING_MEMO_LOCK = threading.Lock()


@contextlib.contextmanager
def orth_scoring_memo_scope() -> Iterator[None]:
    """Enable the fit-scoped raw-MI-baseline / corr-matrix memo for one ``MRMR.fit()`` call, then clear
    it. Nesting-safe: an inner scope reuses the outer cache; the outer owner clears it."""
    with _SCORING_MEMO_LOCK:
        if _SCORING_MEMO["depth"] == 0:
            _SCORING_MEMO["cache"] = {}
        _SCORING_MEMO["depth"] += 1
    try:
        yield
    finally:
        with _SCORING_MEMO_LOCK:
            _SCORING_MEMO["depth"] -= 1
            if _SCORING_MEMO["depth"] == 0:
                _SCORING_MEMO["cache"] = None  # the outermost scope clears; an inner or concurrent one reuses the table


def _col_hash(X: pd.DataFrame, c: str) -> tuple:
    """Content-hash key for one column, double precision-normalized so two callers casting to different dtypes for OTHER purposes still key identically here (the
    actual computation below still uses each caller's own ``dtype``, folded into the outer cache key separately)."""
    from .._fe_resident_operands import _content_hash

    # Intentional float64: the content-hash key must be identical for every caller dtype, so the key is normalised to f64 here.
    arr = np.ascontiguousarray(
        # Intentional float64: the content-hash key is normalised to 64 bits for every caller dtype
        np.asarray(X[c].to_numpy(), dtype=np.float64)
    )  # Intentional float64: the content key must not collapse columns that differ below float32 precision
    return (str(c), arr.shape, _content_hash(arr))


def cached_raw_mi_baseline(
    cols: Sequence[str],
    raw_mat: np.ndarray,
    y_int: np.ndarray,
    *,
    nbins: int,
) -> dict[str, float]:
    """Return ``{col: MI(col; y_int)}`` for the caller's OWN already-built ``(n, len(cols))`` matrix
    ``raw_mat`` (columns aligned 1:1 with ``cols``), computed via ONE ``_mi_classif_batch`` call.

    Deliberately takes the PREPARED matrix rather than ``(X, cols, dtype)``: the raw-MI-baseline callers across the orth-FE family do not all pre-process
    identically (some pass a raw ``_crit_np_dtype()``-cast slice straight through, letting ``_mi_classif_batch`` handle NaN internally; others pre-fill NaN with the
    column mean before casting) - reusing each caller's own already-built matrix keeps that convention exactly intact; the memo only adds a cache layer in front of
    the identical ``_mi_classif_batch`` call, it never changes what gets computed.

    Memoized PER COLUMN within an active :func:`orth_scoring_memo_scope` keyed by ``(column content hash
    + dtype + shape, y_int content hash, nbins)`` - a caller requesting a subset of already-cached columns
    (same content, same dtype, same NaN treatment) is a pure cache hit; any new columns are batched together in ONE ``_mi_classif_batch`` call (not one call per
    miss). Outside an active scope this is unconditionally a full fresh batch call - byte-for-byte identical to calling ``_mi_classif_batch(raw_mat, y_int,
    nbins=nbins)`` directly.
    """
    from ._orth_mi_backends import _mi_classif_batch

    cols = list(cols)
    if not cols:
        return {}
    _memo = _SCORING_MEMO["cache"]
    if _memo is None:
        mi = _mi_classif_batch(raw_mat, y_int, nbins=nbins)
        return {c: float(v) for c, v in zip(cols, mi.tolist())}
    from .._fe_resident_operands import _content_hash

    y_hash = _content_hash(np.ascontiguousarray(np.asarray(y_int, dtype=np.int64)))
    result: dict[str, float] = {}
    missing_idx: list[int] = []
    missing_cols: list[str] = []
    keys: dict[str, tuple] = {}
    from ._orth_mi_backends import _column_signatures

    # each column's signature read from the matrix in place (dtype, length and its content hash): a contiguous copy of every column only to hash it took a strided pass per
    # column, 10000 of them in a 100000 x 10000 fit
    sigs = _column_signatures(np.asarray(raw_mat)) if np.ndim(raw_mat) == 2 else None
    for j, c in enumerate(cols):
        key: tuple
        if sigs is not None:
            key = ("raw_mi_col", c, sigs[j], y_hash, int(nbins))
        else:
            col_arr = np.ascontiguousarray(raw_mat[:, j])
            key = ("raw_mi_col", c, col_arr.shape, str(col_arr.dtype), _content_hash(col_arr), y_hash, int(nbins))
        keys[c] = key
        hit = _memo.get(key)
        if hit is None:
            missing_idx.append(j)
            missing_cols.append(c)
        else:
            result[c] = hit
    if missing_idx:
        raw = np.asarray(raw_mat)
        # a matrix of which nothing is known yet goes to the scorer in its own layout (the scorer copies only the column blocks it needs); the unknown columns of a
        # partly known one are gathered and scored a block at a time (a column's MI does not depend on its batch), not copied out all at once (1.1 GB at 100000 x 3000)
        mi = _mi_classif_batch(raw, y_int, nbins=nbins) if len(missing_idx) == len(cols) else _missing_columns_mi(raw, missing_idx, y_int, nbins)
        for c, v in zip(missing_cols, mi.tolist()):
            fv = float(v)
            result[c] = fv
            _memo[keys[c]] = fv
    return result


_MISSING_BLOCK_BYTES = 256 << 20  # the gathered copy of the unknown columns scored per call


def _missing_columns_mi(raw: np.ndarray, missing_idx: Sequence[int], y_int: np.ndarray, nbins: int) -> np.ndarray:
    """MI of the columns ``missing_idx`` of ``raw``, gathered and scored in blocks of at most ``_MISSING_BLOCK_BYTES``."""
    from .._fast_host_ops import take_columns
    from ._orth_mi_backends import _mi_classif_batch

    idx = np.asarray(missing_idx, dtype=np.int64)
    step = max(1, _MISSING_BLOCK_BYTES // max(1, int(raw.shape[0]) * raw.dtype.itemsize))
    parts = [np.asarray(_mi_classif_batch(take_columns(raw, idx[a : a + step]), y_int, nbins=nbins)).ravel() for a in range(0, idx.size, step)]
    return np.concatenate(parts)


def shared_raw_mi_baseline(cols: Sequence[str], raw_mat: np.ndarray, y_int: np.ndarray, *, nbins: int) -> dict[str, float]:
    """:func:`cached_raw_mi_baseline` for the variants that joined the shared memos (jmim, cmim); a plain batch under ``MLFRAME_ORTH_SHARED_MEMO=0``."""
    from ._orth_mi_backends import _mi_classif_batch

    if orth_shared_memo_enabled():
        return cached_raw_mi_baseline(cols, raw_mat, y_int, nbins=nbins)
    cols = list(cols)
    if not cols:
        return {}
    return dict(zip(cols, (float(v) for v in _mi_classif_batch(raw_mat, y_int, nbins=nbins).tolist())))


def cached_ksg_columns(X: np.ndarray, y_codes: np.ndarray, *, n_neighbors: int, random_state: int, device_block: Any = None) -> np.ndarray:
    """KSG MI of every column of the finite matrix ``X`` against the discrete target codes ``y_codes`` (``ksg_mi_discrete_target_columns``: each column draws its Kraskov noise
    from its own ``RandomState(random_state)``, so a column's value depends on its content alone), remembered per column within an active :func:`orth_scoring_memo_scope`.

    The KSG gate and the ensemble scorer compute the same columns (the raw columns and the engineered pool) with the same ``k`` and seed; with the memo the second is a lookup.
    The key normalises the column to double precision, so a single- and a double-precision copy of the same values share an entry (the kernel widens to double either way).
    It is the 128-bit hash of ``_column_content_hash``, the same integers on the host and the device: ``device_block`` (the columns as one resident ``(k, n)`` block, as the scorer
    ensemble holds them) is hashed in place, and the columns that miss are scored from that block, so the host transposes, widening and uploads are skipped.
    """
    from .._fe_frame_device_store import select_columns
    from .._ksg_cd_fast import ksg_mi_discrete_target_columns

    _memo = _SCORING_MEMO["cache"]
    if _memo is None or X.shape[1] == 0:
        plain: np.ndarray = ksg_mi_discrete_target_columns(X, y_codes, n_neighbors=int(n_neighbors), random_state=int(random_state))
        return plain
    from .._fe_resident_operands import _content_hash

    from .._column_content_hash import column_hashes_device, column_hashes_host

    y_hash = _content_hash(np.ascontiguousarray(np.asarray(y_codes, dtype=np.int64)))
    out = np.empty(X.shape[1], dtype=np.float64)  # Intentional float64: MI output vector of the scorers
    missing: list = []
    shape = (int(X.shape[0]),)
    hashes = column_hashes_device(device_block) if device_block is not None else column_hashes_host(X)
    keys = [("ksg_col", shape, int(h1), int(h2), y_hash, int(n_neighbors), int(random_state)) for h1, h2 in hashes.tolist()]
    for j, key in enumerate(keys):
        hit = _memo.get(key)
        if hit is None:
            missing.append(j)
        else:
            out[j] = hit
    if missing:
        if device_block is None:
            fresh = ksg_mi_discrete_target_columns(select_columns(X, missing), y_codes, n_neighbors=int(n_neighbors), random_state=int(random_state))
        else:
            fresh = _ksg_missing_in_blocks(X, y_codes, device_block, missing, int(n_neighbors), int(random_state))
        for j, v in zip(missing, np.asarray(fresh).tolist()):
            out[j] = v
            _memo[keys[j]] = float(v)
    return out


def _ksg_missing_in_blocks(X: Any, y_codes: Any, device_block: Any, missing: list, n_neighbors: int, random_state: int) -> np.ndarray:
    """KSG of the columns ``missing`` of ``X`` scored from the resident ``(k, n)`` ``device_block``, in blocks of columns sized to the calling thread's pool room and halved on out of memory.

    The gather of every missing row of the block at once (173 MB at 30000 rows) did not fit a stage slot pool shared by the scorer threads, and the error dropped the whole ensemble. Each
    column draws the same fresh noise whatever its block (``ksg_mi_discrete_target_columns``), so the blocks give the values of one call. A single column that still does not fit is scored
    from its host values."""
    import cupy as cp

    from .._device_blocks import first_block, run_column_blocks
    from .._fe_frame_device_store import select_columns
    from .._ksg_cd_fast import ksg_mi_discrete_target_columns

    miss = np.asarray(missing, dtype=np.int64)

    def score(lo: int, hi: int) -> np.ndarray:
        """The KSG values of the missing columns ``lo:hi``."""
        cols = miss[lo:hi]
        try:
            if cols.size == device_block.shape[0]:
                sub = device_block
            elif int(cols[-1]) - int(cols[0]) + 1 == cols.size:
                sub = device_block[int(cols[0]) : int(cols[-1]) + 1]  # consecutive rows: a view, no copy
            else:
                sub = device_block[cp.asarray(cols)]
            return np.asarray(ksg_mi_discrete_target_columns(select_columns(X, cols.tolist()), y_codes, n_neighbors=n_neighbors, random_state=random_state, device_block=sub))
        except cp.cuda.memory.OutOfMemoryError:
            if cols.size > 1:
                raise  # run_column_blocks halves the block
            logger.warning("KSG of one column scored from its host values: the slot pool cannot hold its resident rows")
            return np.asarray(ksg_mi_discrete_target_columns(select_columns(X, cols.tolist()), y_codes, n_neighbors=n_neighbors, random_state=random_state))

    first = first_block(cp, int(device_block.shape[1]), len(missing), int(device_block.dtype.itemsize), 4)
    return np.concatenate(run_column_blocks(cp, len(missing), first, score))


def orth_shared_memo_enabled() -> bool:
    """Whether the cross-variant shared memos (quantile codes, per-column scorer values, the basis in-flight guard, meta's correlation matrix) are on;
    ``MLFRAME_ORTH_SHARED_MEMO=0`` turns them off, every call then computes as if it were alone."""
    import os

    return os.environ.get("MLFRAME_ORTH_SHARED_MEMO", "1").strip() != "0"


def _shared_memo() -> "dict | None":
    """The fit-scoped table when a scope is active and the shared memos are on, else ``None``."""
    memo = _SCORING_MEMO["cache"]
    if memo is None or not orth_shared_memo_enabled():
        return None
    return cast(dict, memo)


_HASH_BLOCK_COLS = (
    64  # columns hashed per transposed block: 64 x 30000 float32 is 7.7 MB, where one transposed copy of the whole matrix was 229 MB per scorer thread
)
_COLUMN_HASHES: "list[tuple]" = (
    []
)  # [(weak reference to a matrix, its layout key, its column hashes)]: the scorers of one batch hash the same matrix; a dead matrix never matches, so a new one at its address is hashed afresh
_COLUMN_HASHES_LOCK = threading.Lock()


def _column_blocks(X: np.ndarray) -> "Iterator[tuple[int, np.ndarray]]":
    """``(j0, rows)`` over blocks of ``_HASH_BLOCK_COLS`` columns of the 2-D ``X``, ``rows`` holding the block's columns as C-contiguous rows (the same bytes as ``np.ascontiguousarray(X[:, j])``).

    A row-major matrix is transposed by the tiled transpose: numpy's strided copy of ``X[:, j0:j1].T`` was 0.7 s per 30000 x 2000 float32 matrix inside the fit (a cache line used per element), the
    tiled copy shares each line among 16 neighbouring columns. A column-major matrix needs no copy."""
    from .._fast_host_ops import rows_of_columns

    tiled = bool(X.flags.c_contiguous) and X.shape[1] > 1
    for j0 in range(0, X.shape[1], _HASH_BLOCK_COLS):
        j1 = min(X.shape[1], j0 + _HASH_BLOCK_COLS)
        yield j0, (rows_of_columns([X[:, j] for j in range(j0, j1)]) if tiled else np.ascontiguousarray(X[:, j0:j1].T))


def _column_hashes(X: np.ndarray) -> list:
    """The content hash of every column of the 2-D ``X``, from transposed blocks of ``_HASH_BLOCK_COLS`` columns, remembered for the last two matrices."""
    from .._fe_resident_operands import _content_hash

    layout = (int(X.__array_interface__["data"][0]), X.shape, X.strides, X.dtype.str)
    with _COLUMN_HASHES_LOCK:
        for ref, key, hashes in _COLUMN_HASHES:
            if key == layout and ref() is X:
                return list(hashes)
    if X.dtype in (np.float32, np.float64):  # Intentional float64: dtype dispatch, not a cast
        # float32 / double: the 128-bit column hash read from the matrix in place (no transposed copy); integers keep the exact byte hash below (widening a large int64 to double would merge values)
        from .._column_content_hash import column_hashes_host

        hashes = [tuple(h) for h in column_hashes_host(X).tolist()]
    else:
        hashes = []
        for _j0, rows in _column_blocks(X):
            hashes.extend(_content_hash(rows[r]) for r in range(rows.shape[0]))
    with _COLUMN_HASHES_LOCK:
        _COLUMN_HASHES.insert(0, (weakref.ref(X), layout, hashes))
        del _COLUMN_HASHES[2:]
    return hashes


def _column_keys(X: np.ndarray, tag: tuple) -> list[tuple]:
    """One key per column of the 2-D ``X``: ``tag`` plus the column's dtype, length and content hash."""
    return [(*tag, str(X.dtype), int(X.shape[0]), h) for h in _column_hashes(X)]


def _array_hash(a: np.ndarray) -> tuple:
    """Content key of a whole array (``y`` and the like): dtype, shape and hash."""
    from .._fe_resident_operands import _content_hash

    arr = np.ascontiguousarray(np.asarray(a))
    return (str(arr.dtype), arr.shape, _content_hash(arr))


def quantile_code_dtype(nbins: int) -> type:
    """The dtype the shared quantile codes are stored at: bytes when ``nbins`` <= 255, else int64 (callers cast to the width they compute at)."""
    return np.uint8 if int(nbins) <= 255 else np.int64


def cached_quantile_codes(X: np.ndarray, *, nbins: int, method: str, compute: "Callable[[np.ndarray], Sequence[np.ndarray]]") -> list[np.ndarray]:
    """Per-column quantile codes of the 2-D ``X`` from ``compute(sub_matrix)`` (one code vector per column), remembered per column within an active
    :func:`orth_scoring_memo_scope`.

    jmim, cmim and tc bin the same raw and engineered columns with the same ``nbins``: the binners code each column from its own values alone, so a column's
    codes depend on its content, ``nbins`` and the binner (``method``). ``method="quantile"`` is the equi-frequency code of ``_quantile_bin``: the batched
    ``quantile_bin_batched`` and the blocked ``quantile_bin_columns`` both reproduce it (equal codes, checked by the tests), so jmim, tc and cmim share one entry;
    ``compute`` returns codes at :func:`quantile_code_dtype`. The misses are binned in ONE ``compute`` call. The stored vectors are shared between callers:
    they are read-only (``writeable=False``), the consumers cast or read them."""
    memo = _shared_memo()
    if memo is None or X.ndim != 2 or X.shape[1] == 0:
        return [np.asarray(c) for c in compute(X)]
    keys = _column_keys(X, ("qcodes", str(method), int(nbins)))
    out: list = [memo.get(k) for k in keys]
    missing = [j for j, v in enumerate(out) if v is None]
    if missing:
        from mlframe.feature_selection.filters._fe_frame_device_store import select_columns

        fresh = compute(X if len(missing) == X.shape[1] else select_columns(X, missing))  # the copy stays registered with the frame store
        for j, codes in zip(missing, fresh):
            arr = np.asarray(codes)
            arr.flags.writeable = False
            memo[keys[j]] = arr
            out[j] = arr
    return cast("list[np.ndarray]", out)


def cached_column_values(X: np.ndarray, y: np.ndarray, *, scorer: str, params: tuple, batch: "Callable[[np.ndarray], np.ndarray]") -> np.ndarray:
    """``batch(X)`` (one score per column of the 2-D ``X`` against ``y``), remembered per column within an active :func:`orth_scoring_memo_scope`.

    Only for scorers whose value of a column is the same whatever other columns share its batch (plug-in MI, copula MI, dCor and HSIC with one seeded
    subsample drawn from ``y``'s length and the seed): the key is the column content, ``y``, the scorer name and ``params`` (its hyper-parameters and seed).
    The misses are scored in ONE ``batch`` call."""
    memo = _shared_memo()
    if memo is None or X.ndim != 2 or X.shape[1] == 0:
        return np.asarray(batch(X), dtype=np.float64)  # Intentional float64: scorer values as a double precision vector
    keys = _column_keys(X, ("colscore", str(scorer), tuple(params), _array_hash(y)))
    out = np.empty(X.shape[1], dtype=np.float64)  # Intentional float64: scorer values as a double precision vector
    missing = []
    for j, k in enumerate(keys):
        hit = memo.get(k)
        if hit is None:
            missing.append(j)
        else:
            out[j] = hit
    if missing:
        sub = X if len(missing) == X.shape[1] else np.ascontiguousarray(X[:, missing])
        fresh = np.asarray(batch(sub), dtype=np.float64).ravel()  # Intentional float64: scorer values
        for j, v in zip(missing, fresh.tolist()):
            out[j] = v
            memo[keys[j]] = float(v)
    return out


_CORR_BLOCK_ROWS = 1000
"""Columns standardised together by the blocked |corr| build: 240 MB of double at 30000 rows."""


def _corr_needs_blocks(k: int, n: int) -> bool:
    """Whether ``np.corrcoef`` over ``k`` columns of ``n`` rows (its double copy of the stacked block, the stack itself and the ``k x k`` result) exceeds a quarter of the
    free memory: 10000 columns of a 30000-row subsample asked 4.5 GB and the 100000 x 10000 fit ran out of host memory there."""
    from .._feature_engineering_mem_budget import host_share_bytes

    need = k * n * (8 + 4) + 2 * k * k * 8
    return need > host_share_bytes(1 << 40, 0.25)


def _blocked_abs_corrcoef(rows: "Sequence[np.ndarray]") -> np.ndarray:
    """``np.abs(np.corrcoef(np.vstack(rows)))`` without the stacked double copy: the rows are centred in double ``_CORR_BLOCK_ROWS`` at a time and the covariance is formed block
    against block; the operations per entry are those of ``np.corrcoef`` (mean per row, centred dot products over ``n - 1``, divided by both standard deviations, clipped
    to [-1, 1]), only the matrix product is cut into blocks."""
    k, n = len(rows), int(rows[0].shape[0])
    bounds = [(i, min(k, i + _CORR_BLOCK_ROWS)) for i in range(0, k, _CORR_BLOCK_ROWS)]

    def centred(i0: int, i1: int) -> np.ndarray:
        """Rows ``i0:i1`` in double, each less its mean."""
        blk = np.array([np.asarray(r, dtype=np.float64) for r in rows[i0:i1]])  # Intentional float64: np.corrcoef centres and multiplies in double
        blk -= blk.mean(axis=1)[:, None]
        return blk

    fact = float(n - 1)
    out = np.empty((k, k), dtype=np.float64)  # Intentional float64: the |corr| matrix np.corrcoef returns
    for bi, (i0, i1) in enumerate(bounds):
        a = centred(i0, i1)
        for j0, j1 in bounds[bi:]:
            b = a if j0 == i0 else centred(j0, j1)
            out[i0:i1, j0:j1] = np.dot(a, b.T) / fact
            if j0 != i0:
                out[j0:j1, i0:i1] = out[i0:i1, j0:j1].T
    std = np.sqrt(np.diagonal(out).copy())
    out /= std[:, None]
    out /= std[None, :]
    np.clip(out, -1.0, 1.0, out=out)
    return np.abs(out, out=out)


def cached_dense_finite_corr_matrix(
    X: pd.DataFrame,
    cols: Optional[Sequence[str]],
    *,
    dtype: DTypeLike,
    exact_above: Optional[float] = None,
) -> tuple[list[str], np.ndarray]:
    """Dense NaN-mean-filled Pearson ``|corr|`` matrix over ``cols`` (``None`` = all numeric columns of
    ``X``), dropping constant / all-NaN columns - the shared build both ``_orthogonal_cluster_basis_fe._discover_clusters`` and
    ``_orthogonal_diff_basis_fe.detect_correlated_pairs`` need (identical NaN-fill + corrcoef recipe).

    Memoized (whole-list key, mirroring ``_orth_dedup._dedup_cache_key``) within an active
    :func:`orth_scoring_memo_scope`; a pure fresh build outside an active scope - byte-for-byte identical
    to the inline build either caller used to do itself.

    Returns ``(dense_names, abs_corr)`` where ``abs_corr`` is the ``len(dense_names) x len(dense_names)``
    absolute-Pearson matrix (an empty ``(0, 0)`` array when fewer than 2 dense columns survive filtering). Inside a scope it is a
    :class:`._abs_corr_matrix.CompactAbsCorr`; read it with ``abs_corr_pairs`` / ``abs_corr_submatrix`` / ``abs_corr_offdiag_max``, which take either form.

    ``exact_above`` (the caller's correlation threshold) lets the device twin build the matrix (:mod:`.._dense_abs_corr_device`): every value at or above it, and every
    value among the columns that have one, equals the host build's; the rest is single precision and below it.
    """
    if cols is None:
        cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cols = [c for c in cols if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]

    def _build() -> tuple[list[str], np.ndarray]:
        """Compute the dense-column names and their absolute-Pearson correlation matrix."""
        from .._dense_abs_corr_device import dense_abs_corr_device, host_filled

        if exact_above is not None:
            got = dense_abs_corr_device(X, cols, dtype, float(exact_above))
            if got is not None:
                return got
        dense_arrays: list[np.ndarray] = []
        dense_names: list[str] = []
        for c in cols:
            arr = host_filled(X, c, dtype)
            if arr is None:
                continue
            dense_arrays.append(arr)
            dense_names.append(c)
        if len(dense_names) < 2:
            return dense_names, np.zeros((0, 0), dtype=_crit_np_dtype())
        if _corr_needs_blocks(len(dense_arrays), int(dense_arrays[0].shape[0])):
            return dense_names, _blocked_abs_corrcoef(dense_arrays)
        mat = np.vstack(dense_arrays)
        corr = np.corrcoef(mat)
        if corr.ndim == 0:
            return dense_names, np.zeros((0, 0), dtype=_crit_np_dtype())
        return dense_names, np.abs(corr)

    _memo = _SCORING_MEMO["cache"]
    if _memo is None or not cols:
        return _build()
    from .._column_content_hash import frame_column_hashes

    hashes = frame_column_hashes(X, cols)  # on the device when the frame store holds the columns; None for a non-float column
    col_keys = tuple(_col_hash(X, c) for c in cols) if hashes is None else (tuple(map(str, cols)), len(X), hashes.tobytes())
    key = ("dense_corr", col_keys, str(dtype), exact_above)
    hit = _memo.get(key)
    if hit is not None:
        return cast("tuple[list[str], np.ndarray]", hit)
    from ._abs_corr_matrix import CompactAbsCorr

    names, full = _build()
    # held for the rest of the fit as single values plus the exact pairs at the threshold (400 MB instead of 800 MB at 10000 columns); the consumers read it through
    # abs_corr_pairs / abs_corr_submatrix / abs_corr_offdiag_max
    result = (names, CompactAbsCorr(full, exact_above))
    del full
    _memo[key] = result
    return cast("tuple[list[str], np.ndarray]", result)
