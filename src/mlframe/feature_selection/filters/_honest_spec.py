"""Numba specification of the honest supervised null for the plain 'mdlp' binning strategy.

Built once per fit from the same frame and target the production categorisation uses. Columns with 1 < distinct values <= 32 are binned midpoint-wise without
the target (their observed codes are exact under permutation); the rest are supervised and are re-binned by the njit chain on every permuted target. The target
is encoded with the production ``_encode_mdlp_target`` (permutation-invariant), and the target-free collapse fallbacks are precomputed per column.
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fe_frame_ops import fe_column_dtype, fe_column_is_numeric, fe_column_values
from collections.abc import Sequence
from typing import Any

import numpy as np
from mlframe._finite import all_finite
import pandas as pd
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
from mlframe.feature_selection.filters.discretization import quantiles_of_sorted, radix_sorted_f32
from mlframe.feature_selection.filters.discretization._quantile_radix import edge_quantiles_f32

_LOW_CARD_CAP = 32  # compute_col_edges default (kwargs 'low_card_cap')
_FALLBACK_NBINS = 5  # collapsed_fallback_nbins default


def _pad_rows(rows: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack ragged 1-D rows into a zero-padded 2-D matrix; returns the matrix and each row's length."""
    lengths = np.array([r.size for r in rows], dtype=np.int64)
    width = max(1, int(lengths.max()) if lengths.size else 1)
    # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning)
    out = np.zeros((len(rows), width), dtype=np.float64)
    for j, r in enumerate(rows):
        out[j, : r.size] = r
    return out, lengths


class _FrameColumns:
    """The spec's ``raw`` matrix read from the frame instead of copied out of it: ``raw[:, j]`` is column ``j`` of the frame in the matrix dtype (zeros for a column that is not numeric), or the
    median-filled column held in ``filled`` when the frame's column has NaN. The dense copy was the largest array of the spec (4 to 8 bytes per cell, 400 to 800 MB at a million rows by
    100 columns) and duplicated the frame the fit holds anyway; the spec lives on the fit's closure, which is dropped after the fit and never pickled."""

    def __init__(self, X: pd.DataFrame, cols: Sequence[str], n: int, dtype: Any, filled: "dict[int, np.ndarray]"):
        self._X = X
        self._cols = [c if fe_column_is_numeric(X, c) else None for c in cols]
        self._filled = filled
        self.dtype = np.dtype(dtype)
        self.shape = (int(n), len(self._cols))

    def __eq__(self, other: object) -> bool:
        """Equal when both read the same columns in the same dtype and shape (NaN equal): two specs built from the same frame compare equal like two dense matrices would."""
        if not isinstance(other, _FrameColumns):
            return NotImplemented
        if self.shape != other.shape or self.dtype != other.dtype:
            return False
        return all(np.array_equal(self[:, j], other[:, j], equal_nan=True) for j in range(self.shape[1]))

    __hash__ = None  # type: ignore[assignment]  # a view of a mutable frame: compared by value, never a dict key

    def __getitem__(self, key: tuple) -> np.ndarray:
        """Column ``key[1]`` for ``key[0] == slice(None)``."""
        rows, j = key
        if rows != slice(None):
            raise IndexError("_FrameColumns serves whole columns only")
        return self.column(int(j), self.dtype)

    def column(self, j: int, dtype: Any) -> np.ndarray:
        """Column ``j`` in ``dtype``: a float32 column of the frame is read as it is when ``dtype`` is float32 (no widening copy), a median-filled one is converted from its double-precision fill."""
        if j in self._filled:
            return self._filled[j].astype(dtype, copy=False)
        name = self._cols[j]
        if name is None:
            return np.zeros(self.shape[0], dtype=dtype)
        return np.asarray(fe_column_values(self._X, name), dtype=dtype)


def _exact_in_float32(dtype: Any) -> bool:
    """Whether every value of a column of ``dtype`` is the same number in float32: float32 itself, the lazy engineered float32 column, booleans and the integers of at most 16 bits (the target the frame carries is one)."""
    from ._lazy_engineered import LazyEngineeredDtype

    if isinstance(dtype, LazyEngineeredDtype):
        return True
    return isinstance(dtype, np.dtype) and (dtype == np.float32 or dtype == np.bool_ or (dtype.kind in "iu" and dtype.itemsize <= 2))


def _float32_exact_flags(X: pd.DataFrame, cols: Sequence[str], nan_by_col: "dict[int, np.ndarray]") -> np.ndarray:
    """Per column of ``cols``: whether the spec serves it in float32 without changing a value. A column the frame does not have or that is not numeric is served as zeros (exact); a numeric one is exact when
    its dtype is float32 in value and it has no NaN to fill."""
    flags = np.ones(len(cols), dtype=np.bool_)
    for j, c in enumerate(cols):
        if c not in X.columns:
            continue
        dt = fe_column_dtype(X, c)  # read from the backing array: ``X[c]`` built two Series per column
        if not pd.api.types.is_numeric_dtype(dt):
            continue
        flags[j] = _exact_in_float32(dt) and j not in nan_by_col
    return flags


def _scan_column(X: pd.DataFrame, c: str) -> tuple:
    """How the spec reads column ``c`` of ``X``: ``("absent",)`` (not in the frame), ``("categorical",)`` (not numeric), ``("clean",)`` (float32 in value and finite: served from the frame as it is),
    ``("filled", values, nan mask)`` (NaN or double precision: the median-filled double column) or ``("unusable",)`` (an infinity, or only NaN: the spec cannot be built).
    """
    if c not in X.columns:
        return ("absent",)
    col = X[c]
    if not pd.api.types.is_numeric_dtype(col):
        return ("categorical",)
    if _exact_in_float32(col.dtype) and all_finite(np.asarray(col.to_numpy(), dtype=np.float32)):
        return ("clean",)
    prepared = _median_filled_column(col)
    if prepared is None:
        return ("unusable",)
    return ("filled", prepared[0], prepared[1])


def _median_filled_column(col: pd.Series) -> "tuple[np.ndarray, np.ndarray] | None":
    """``(values, NaN mask)`` of a numeric column with NaN replaced by the column median, or ``None`` when it holds an infinity or only NaN.

    The production categorisation fills NaN with the column median before binning (``_handle_missing``): the cut search, the fallback edges and the unique-value count all see the filled
    column. The NaN rows keep their own code afterwards."""
    v = np.asarray(col.to_numpy(), dtype=np.float64)  # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning)
    if np.isinf(v).any():
        return None
    nan_here = np.isnan(v)
    if nan_here.all():
        return None
    if nan_here.any():
        v = np.where(nan_here, float(np.nanmedian(v)), v)
    return v, nan_here


def _scan_columns(X: pd.DataFrame, cols: Sequence[str]) -> "list[tuple] | None":
    """The scan of every column of ``cols`` (see :func:`_scan_column`), in column order; ``None`` when a column is unusable.

    Each column is read, checked and (when it has NaN) filled on its own, so the columns are scanned on the edge-jobs pool (a lazy engineered column is replayed there too).
    """
    from concurrent.futures import ThreadPoolExecutor

    from ._adaptive_nbins import _resolve_edge_jobs

    clean = _clean_float32_columns(X, cols)

    # a float32 column the finite pass already cleared is clean without a second read; only the others go to the pool (a task per cleared column was 10000 submits of about 60 us each
    # at 100000 x 10000, for no work)
    scans: list = [("clean",) if j in clean else None for j in range(len(cols))]
    todo = [j for j in range(len(cols)) if j not in clean]
    jobs = _resolve_edge_jobs(None, len(todo))
    if jobs > 1 and len(todo) > 1:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for j, scan in zip(todo, pool.map(lambda j: _scan_column(X, cols[j]), todo)):
                scans[j] = scan
    else:
        for j in todo:
            scans[j] = _scan_column(X, cols[j])
    return None if any(scan[0] == "unusable" for scan in scans) else scans


def _clean_float32_columns(X: pd.DataFrame, cols: Sequence[str]) -> "set[int]":
    """Positions in ``cols`` of the numpy float32 columns of ``X`` without a NaN or an infinity (``_scan_column`` calls them clean), found by one finite pass over the frame matrix they are views of
    (``columns_all_finite``): read one at a time, each column of a frame built from a row-major matrix strides the whole matrix."""
    from ._fast_host_ops import columns_all_finite
    from ._fe_frame_ops import _pandas_column_array

    picked: list = []
    arrays: list = []
    for j, c in enumerate(cols):
        if c not in X.columns:
            continue
        arr = _pandas_column_array(X, c)
        if type(arr) is np.ndarray and arr.dtype == np.float32 and arr.ndim == 1:
            picked.append(j)
            arrays.append(arr)
    if not arrays:
        return set()
    ok = columns_all_finite(arrays)
    return {j for j, f in zip(picked, ok.tolist()) if f}


def _fold_scans(scans: "list[tuple]") -> "tuple[dict[int, np.ndarray], dict[int, np.ndarray], list[int]]":
    """``(median-filled columns, NaN masks, indices of the numeric columns)`` of the scans, each keyed by column index: only a column that has NaN is kept filled and masked; an absent or non-numeric
    (categorical) column keeps its observed codes, as the low-cardinality numeric ones do."""
    filled: dict[int, np.ndarray] = {}
    nan_by_col: dict[int, np.ndarray] = {}
    numeric_js: list[int] = []
    for j, scan in enumerate(scans):
        if scan[0] == "filled" and scan[2].any():
            nan_by_col[j] = scan[2]
            filled[j] = scan[1]
        if scan[0] in ("clean", "filled"):
            numeric_js.append(j)
    return filled, nan_by_col, numeric_js


def _column_edge_sets(raw: Any, f32_exact: np.ndarray, numeric_js: "list[int]") -> "list[tuple[bool, np.ndarray, np.ndarray]]":
    """``(is continuous, ranked-quantile edges, fallback edges)`` of each numeric column of ``numeric_js``, in that order.

    The distinct-value count and the two quantile edge sets of a column read only that column, so the columns run on the edge-jobs pool."""
    from concurrent.futures import ThreadPoolExecutor

    from ._adaptive_nbins import _resolve_edge_jobs

    def _edges_of(j: int) -> "tuple[bool, np.ndarray, np.ndarray]":
        """``(is continuous, ranked-quantile edges, fallback edges)`` of the filled column ``j``."""
        # One sort serves the distinct count and both quantile edge sets (all three are order-invariant, and the percentile selection and the unique pass are cheap on sorted input). A column that is float32 in
        # value is sorted by the radix sort in float32 (4.4 ms against numpy's 36 ms for 500000 values) and widened after: the edges are the same numbers.
        if f32_exact[j]:
            return _edges_of_f32(raw.column(j, np.float32))
        v = np.sort(raw[:, j]).astype(np.float64, copy=False)  # Intentional float64: the edges are computed in double precision from the (exactly widened) sorted column
        return _edges_of_sorted(v)

    fractions = np.linspace(0.0, 100.0, _FALLBACK_NBINS + 1) / 100.0

    def _edges_of_f32(col: np.ndarray) -> "tuple[bool, np.ndarray, np.ndarray]":
        """:func:`_edges_of` of a column that is float32 in value, given as float32: the distinct-count test and the quantiles by selection (``edge_quantiles_f32``, the same numbers as from the
        sorted column, 0.29 ms against 1.0 ms of the radix sort a column of 100000 rows), the sorted column for a short one."""
        got = edge_quantiles_f32(col, fractions, _LOW_CARD_CAP)
        if got is None:
            return _edges_of_sorted(radix_sorted_f32(col).astype(np.float64, copy=False))  # Intentional float64: the edges are computed in double precision from the (exactly widened) sorted column
        low, full = got
        return _no_edges() if low else _edges_of_quantiles(full)

    def _no_edges() -> "tuple[bool, np.ndarray, np.ndarray]":
        """The edge sets of a low-cardinality column: none (its observed values are its codes)."""
        return False, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)  # Intentional float64: MDLP cut search at the production binning width

    def _edges_of_sorted(v: np.ndarray) -> "tuple[bool, np.ndarray, np.ndarray]":
        """The edge sets of a column from its sorted values."""
        if 1 + int(np.count_nonzero(v[1:] != v[:-1])) <= _LOW_CARD_CAP:
            return _no_edges()
        # The quantiles are read off the sorted vector once, with numpy's own interpolation (``quantiles_of_sorted``; ``np.percentile`` twice was two partitions of the column, 7 ms of 500000
        # values, the second most expensive step of the scan).
        return _edges_of_quantiles(quantiles_of_sorted(v, fractions))

    def _edges_of_quantiles(full: np.ndarray) -> "tuple[bool, np.ndarray, np.ndarray]":
        """The edge sets of a continuous column from its quantiles. Both are the inner values of the same quantiles of the finite column; they differ only in where the duplicates are removed
        (``_edges_from_quantiles`` takes the distinct values of all the quantiles and drops the two ends, ``_fallback_edges`` drops the ends and takes the distinct values)."""
        distinct = np.unique(full)
        # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning)
        ranked = np.asarray(distinct[1:-1], dtype=np.float64) if distinct.size > 2 else np.empty(0, dtype=np.float64)
        return True, ranked, np.asarray(np.unique(full[1:-1]), dtype=np.float64)  # Intentional float64: MDLP cut search at the production binning width

    jobs = _resolve_edge_jobs(None, len(numeric_js))
    if jobs > 1 and len(numeric_js) > 1:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            return _pooled_edge_sets(pool, raw, f32_exact, numeric_js, _edges_of, _edges_of_f32)
    return [_edges_of(j) for j in numeric_js]


# bench-attempt-rejected (2026-12-19): the float32 columns' edge sets from the device quantile order statistics (``quantile_order_stats_device``
# on runs of frame-matrix columns; bit-identical edge sets, row- and column-major frames). 100000 rows x 1000 columns: host pool 0.59 s, device
# alone 0.66 s, and a device share on a side thread next to the host pool slower still (share 0.3: 0.74 s, 0.5: 1.05 s): the device route's own
# host work, the parallel column copy and the upload, takes the cores the host sort needs. The host radix path stays.
#: Float32 columns per task of the pooled edge search: a run of adjacent frame-matrix columns is copied as rows by the task itself (16 float32 columns are one cache line of a row).
_EDGE_TASK_COLUMNS = 16


def _pooled_edge_sets(pool: Any, raw: Any, f32_exact: np.ndarray, numeric_js: "list[int]", edges_of: Any, edges_of_f32: Any) -> list:
    """:func:`_column_edge_sets` on ``pool``. The float32 columns go in tasks of ``_EDGE_TASK_COLUMNS``: a task copies its run of adjacent columns of the frame matrix as rows on its own thread
    (``column_run_rows``; a column of a frame built from a row-major matrix strides the whole matrix, and the radix sort read it strided twice as slowly) and searches each row. The main thread copied
    the blocks (``rows_of_columns``, 64 MB at a time) while the pool searched the previous one, and with the search by selection the copy was most of the stage (0.26 of 0.35 s at 100000 x 1000).
    Other columns are searched one task each, from the frame."""
    from ._fast_host_ops import column_run_rows

    f32_js = [j for j in numeric_js if f32_exact[j]]
    other = [j for j in numeric_js if not f32_exact[j]]

    def _run(chunk: "list[int]") -> list:
        """The edge sets of the float32 columns ``chunk``."""
        cols = [raw.column(j, np.float32) for j in chunk]
        rows = column_run_rows(cols)
        if rows is None:
            return [edges_of_f32(np.ascontiguousarray(c)) for c in cols]
        return [edges_of_f32(rows[r]) for r in range(len(chunk))]

    chunks = [f32_js[b0 : b0 + _EDGE_TASK_COLUMNS] for b0 in range(0, len(f32_js), _EDGE_TASK_COLUMNS)]
    f32_futures = [pool.submit(_run, chunk) for chunk in chunks]
    futures = {j: pool.submit(edges_of, j) for j in other}
    done: dict = {}
    for chunk, f in zip(chunks, f32_futures):
        done.update(zip(chunk, f.result()))
    for j, f in futures.items():
        done[j] = f.result()
    return [done[j] for j in numeric_js]


def _encode_labels(y_raw: np.ndarray, max_depth: int, method: str) -> "tuple[np.ndarray, int]":
    """``(class labels as int64, effective depth)`` of the target: the raw compact classes for the held-out-validated search, the production ``_encode_mdlp_target`` coding otherwise."""
    from .supervised_binning import _encode_mdlp_target

    if method == "oos":
        # Held-out-validated MDLP: the cut search reads the raw (compact) class labels directly.
        _, enc = np.unique(np.asarray(y_raw), return_inverse=True)
        labels, depth_eff = np.asarray(enc.reshape(-1)), int(max_depth)
    else:
        enc = _encode_mdlp_target(np.asarray(y_raw), 64, False, 16, int(max_depth))
        if isinstance(enc, tuple):
            labels, depth_eff = np.asarray(enc[0]), int(enc[1])
        else:
            labels, depth_eff = np.asarray(enc), int(max_depth)
    return np.ascontiguousarray(labels.ravel().astype(np.int64)), depth_eff


@fe_timed("stage:honest_spec")
def build_honest_spec(X: pd.DataFrame, cols: Sequence[str], y_raw: np.ndarray, max_depth: int, method: str = "mdlp") -> dict | None:
    """Spec dict for ``_mdlp_honest_njit.honest_null_columns`` over the first ``len(cols)`` factor columns, or None when a column is not
    usable (non-numeric or non-finite): the caller then keeps the categorise-per-permutation path."""
    n = len(y_raw)
    m = len(cols)
    # float32 frames keep a float32 matrix: widening a float32 value to float64 is exact, so the cut search reads the same numbers (a column with NaN is median-filled in double
    # precision, so any NaN keeps the double matrix); the (n, m) matrix is the largest array of the spec, 4 bytes per cell instead of 8
    # The dtype test alone decides here: the target and the lazy engineered columns the frame carries are float32 in value although their dtype is not float32, and a test that read ``dtype == float32`` turned
    # the matrix to float64 in every fit that has one of them (the sort of the honest null then ran on 8-byte keys). The NaN test comes with the column scan below.
    _numeric = [c for c in cols if fe_column_is_numeric(X, c)]
    _f32_dtypes = bool(_numeric) and all(_exact_in_float32(fe_column_dtype(X, c)) for c in _numeric)
    scans = _scan_columns(X, cols)
    if scans is None:
        return None
    filled, nan_by_col, numeric_js = _fold_scans(scans)
    del scans
    # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning); float32 only when every column is float32 in value and none has NaN
    raw: Any = _FrameColumns(X, cols, n, np.float32 if (_f32_dtypes and not nan_by_col) else np.float64, filled)
    # Per column: float32 in value (its dtype says so and it has no NaN to fill). A block of the honest null whose continuous columns are all such is read, sorted and binned in float32 although the matrix
    # is double: one median-filled column or one column computed in double makes the matrix double, and the other thousand are float32 widened.
    f32_exact = _float32_exact_flags(X, cols, nan_by_col)
    is_cont = np.zeros(m, dtype=np.bool_)
    q_fb_rows = [np.empty(0, dtype=np.float64) for _ in range(m)]  # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning)
    q_rf_rows = [np.empty(0, dtype=np.float64) for _ in range(m)]  # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning)
    for j, (cont, fb, rf) in zip(numeric_js, _column_edge_sets(raw, f32_exact, numeric_js)):
        is_cont[j] = cont
        q_fb_rows[j] = fb
        q_rf_rows[j] = rf
    labels, depth_eff = _encode_labels(y_raw, max_depth, method)
    q_fb, q_fb_len = _pad_rows(q_fb_rows)
    q_rf, q_rf_len = _pad_rows(q_rf_rows)
    nan_mask: "np.ndarray | None" = None
    if nan_by_col:
        nan_mask = np.zeros((n, m), dtype=np.bool_)
        for j, col_mask in nan_by_col.items():
            nan_mask[:, j] = col_mask
    return {
        "method": method,
        "raw": raw,
        "raw_f32_exact": f32_exact,
        "nan_mask": nan_mask,
        "has_nan": nan_mask is not None,
        "is_cont": is_cont,
        "q_fb": q_fb,
        "q_fb_len": q_fb_len,
        "q_rf": q_rf,
        "q_rf_len": q_rf_len,
        "y_enc": labels,
        "n_classes_total": int(labels.max()) + 1,
        "max_depth": depth_eff,
        "min_split_size": 5,
        "val_min_split_size": 5,
        "oos_tolerance": 0.3,
        "holdout_frac": 0.3,
        "alpha": 0.05,
        "n_permutations": 15,
        "seed": 0,
    }


__all__ = ["build_honest_spec"]
