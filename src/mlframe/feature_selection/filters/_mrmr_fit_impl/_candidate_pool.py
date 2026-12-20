"""Pre-screen of the raw columns for the FE families that may run on a smaller column pool (``audits/2026-11-09/fe_candidate_pool_plan.md``).

The FE cascades run on the raw frame BEFORE the screening, so no relevance set exists when they pick their columns. This is the cheap stand-in: each numeric raw column is
quantile-coded on the fit's shared row subsample, its plug-in mutual information with the target codes is read off one joint count, and the G-test of that MI
(``2 m MI`` is chi-square distributed with ``(levels - 1) (classes - 1)`` degrees of freedom when the column is independent of the target) gives a p-value. The pool is the
columns with a p-value below ``p_loose`` (a bound looser than the screening's own FDR cut, so a weak marginal signal that a transform could lift is kept) plus the ``top_k`` columns
by MI, plus every column that has non-finite values on the subsample (they are not judged here).

Only families whose signal shows in the marginal binned MI may use it: a U or window shape does (binned MI sees a non-monotone dependence), an XOR, a fast oscillation, a ratio
partner or a group key does not, and those families keep all columns. ``MRMR(fe_shape_pool="relevant")`` applies the pool to the unary shape families; under the default ``"all"`` they
keep every column while the basis they build on the decision rows fits an eighth of the free memory (several of them run at once). Past it (10000 columns of a 30000-row subsample:
the copula / dCor / HSIC / JMIM / TC variants each held a 20000-column basis and the 100000 x 10000 fit ran out of host memory) they take the pool, cut to the columns of highest
MI that fit, so a wide frame runs them on its most relevant columns instead of failing them.
"""

from __future__ import annotations


import logging
import threading
import weakref
from collections import OrderedDict
from typing import Any, Optional
from collections.abc import Sequence

import numba
import numpy as np

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

DEFAULT_P_LOOSE = 0.2
DEFAULT_TOP_K = 5
DEFAULT_BINS = 10
_PRESCREEN_BLOCK_BYTES = 128 << 20
"""Single-precision bytes of the columns the pre-screen codes and scores together (each column's MI and p-value do not depend on the others): 320 columns of 100000 rows. A fixed
thousand columns took 400 MB a copy at that length and the 10000-column fit grew 2.4 GB there."""
_BASIS_BYTES_PER_SOURCE_ROW = 8 * 3
"""Host bytes a unary family's basis takes per source column and decision row: two degrees in single precision and the double copy its scorer reads (the dCor scorer's 4.47 GiB for
10000 sources at 30000 rows)."""
_WIDE_SHARE = 0.125
_WIDE_CAP_BYTES = 4 << 30
_POOL_MEMO: "OrderedDict[tuple, tuple]" = OrderedDict()
_POOL_MEMO_LOCK = threading.Lock()
_POOL_MEMO_SIZE = 8


@numba.njit(cache=True, nogil=True, parallel=True)
def _joint_counts_njit(codes: np.ndarray, y_dense: np.ndarray, out: np.ndarray) -> None:
    """``out[c, codes[c, i], y_dense[i]] += 1`` over every row ``i`` of every column ``c`` (columns in parallel, each owning its slab)."""
    n_cols, m = codes.shape
    for c in numba.prange(n_cols):
        for i in range(m):
            out[c, codes[c, i], y_dense[i]] += 1


def marginal_mi_pvalues(codes: np.ndarray, levels: np.ndarray, y_codes: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """``(mi, p_value)`` per row of ``codes`` (columns, m) against ``y_codes`` (m,): the plug-in MI in nats and the chi-square p-value of its G statistic."""
    from .._analytic_mi_null import _chi2_sf

    n_cols, m = codes.shape
    _, y_dense = np.unique(y_codes, return_inverse=True)
    ky = int(y_dense.max()) + 1
    width = int(codes.max()) + 1
    if n_cols and m and int(codes.min()) >= 0:
        # the joint table counted in place: the flat-index bincount built four int64 (columns, m) temporaries, 3.2 GB for 1000 columns of 100000 rows; the same integers
        counts = np.zeros((n_cols, width, ky), dtype=np.int64)
        _joint_counts_njit(np.ascontiguousarray(codes), np.ascontiguousarray(y_dense.astype(np.int64)), counts)
        joint = counts.astype(np.float64)  # Intentional float64: counts and their logarithms in the G statistic
    else:  # a negative code: bincount's own error
        joint = np.bincount((np.arange(n_cols)[:, None] * width + codes.astype(np.int64)).ravel() * ky + np.tile(y_dense, n_cols), minlength=n_cols * width * ky).reshape(n_cols, width, ky).astype(np.float64)  # Intentional float64: counts and their logarithms in the G statistic
    px = joint.sum(axis=2, keepdims=True)
    py = joint.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = joint * (np.log(joint) + np.log(float(m)) - np.log(px) - np.log(py))
    mi = np.nansum(np.where(joint > 0, term, 0.0), axis=(1, 2)) / m
    df = np.maximum(1, (np.asarray(levels, dtype=np.float64) - 1.0) * (ky - 1))  # Intentional float64: statistic / reference vector in double precision (compared exactly with its host twin)
    p = np.array([1.0 if d <= 0 or ky < 2 else float(_chi2_sf(max(0.0, 2.0 * m * v), float(d))) for v, d in zip(mi, df)])
    return mi, p


_PRESCREEN_MEMO: "OrderedDict[tuple, tuple]" = OrderedDict()
_PRESCREEN_MEMO_SIZE = 200_000
_PRESCREEN_MEMO_LOCK = threading.Lock()  # its own lock: the pool memo holds _POOL_MEMO_LOCK while the pre-screen runs
"""Per-column pre-screen results kept across calls (a few dozen bytes each): the families ask with column lists that differ by the columns appended in between, on frames
that are new objects, so a whole-list memo misses; a column's result is keyed by its content on the rows, the target codes on them and the bin count."""


def _prescreen(X: Any, y_codes: np.ndarray, idx: np.ndarray, names: "list[str]", n_bins: int) -> "tuple[set, dict, dict]":
    """``(unjudged, mi, p)``: the columns with non-finite values on the rows ``idx`` and, for the others, the plug-in MI and its p-value by name, in blocks of
    ``_PRESCREEN_BLOCK_BYTES`` of single precision; a column seen before (same values on the rows, same target codes) is not coded again."""
    from .._fast_host_ops import rows_of_columns_at
    from .._frame_block_gather import frame_rows_at
    from .._fe_frame_ops import fe_column_values
    from .._numba_utils import quantile_codes_block
    from .._quantile_codes_gpu import quantile_codes_block_auto
    from .._orthogonal_univariate_fe._orth_scoring_memo import _array_hash, _column_keys

    ys = y_codes[idx]
    tag = ("prescreen", int(n_bins), _array_hash(ys))
    unjudged: set = set()
    mi_by: dict = {}
    p_by: dict = {}
    step = max(16, _PRESCREEN_BLOCK_BYTES // max(1, 4 * len(ys)))
    for start in range(0, len(names), step):
        part = names[start : start + step]
        block = frame_rows_at(X, part, idx, np.float32, transposed=True)  # the frame's numpy blocks, one parallel pass a block
        if block is None:  # (columns, rows), one copy, a picked row read across the block's columns
            block = rows_of_columns_at([fe_column_values(X, c) for c in part], idx, np.float32)
        keys = _column_keys(block.T, tag)
        todo = []
        with _PRESCREEN_MEMO_LOCK:
            for j, k in enumerate(keys):
                hit = _PRESCREEN_MEMO.get(k)
                if hit is None:
                    todo.append(j)
                elif hit[0]:
                    unjudged.add(part[j])
                else:
                    mi_by[part[j]], p_by[part[j]] = hit[1], hit[2]
        if not todo:
            continue
        sub = block if len(todo) == len(part) else block[todo]
        del block
        finite = np.isfinite(sub).all(axis=1)
        fresh: dict = {}
        for row in np.flatnonzero(~finite).tolist():
            unjudged.add(part[todo[row]])
            fresh[keys[todo[row]]] = (True, 0.0, 1.0)
        keep = np.flatnonzero(finite)
        if keep.size:
            v = sub if keep.size == sub.shape[0] else np.ascontiguousarray(sub[keep])
            codes = np.empty(v.shape, dtype=np.int16)
            nx = np.empty(v.shape[0], dtype=np.int64)
            quantile_codes_block_auto(v, int(n_bins), codes, nx, host_kernel=quantile_codes_block)
            mi, p = marginal_mi_pvalues(codes, nx, ys)
            for pos, row in enumerate(keep.tolist()):
                name = part[todo[row]]
                mi_by[name], p_by[name] = float(mi[pos]), float(p[pos])
                fresh[keys[todo[row]]] = (False, float(mi[pos]), float(p[pos]))
        _remember_prescreen(fresh)
    return unjudged, mi_by, p_by


def _remember_prescreen(fresh: dict) -> None:
    """Store the per-column results ``fresh`` in the pre-screen memo, dropping its oldest entries past ``_PRESCREEN_MEMO_SIZE``. Two threads that both missed a column store the
    same values (the result is a function of the key), so the lookup and the store need not be one locked step."""
    with _PRESCREEN_MEMO_LOCK:
        _PRESCREEN_MEMO.update(fresh)
        while len(_PRESCREEN_MEMO) > _PRESCREEN_MEMO_SIZE:
            _PRESCREEN_MEMO.popitem(last=False)  # evict-ok: a dropped column's result is recomputed from its values the next time it is asked for


def _numeric_names(X: Any, columns: Optional[Sequence[str]]) -> "list[str]":
    """The numeric columns of ``X`` (among ``columns`` when given), in the given order.

    A column with a numpy dtype is judged by that dtype, read once for the frame; ``X[c].iloc[:1]`` built a Series per column (0.9% of the GPU-idle samples of the
    100000 x 10000 fit, every pool request walking 10000 columns). An extension dtype (nullable, categorical) or a duplicated name keeps the one-row read."""
    kinds: dict = {}
    dup: set = set()
    for c, dt in zip(X.columns, X.dtypes):
        if c in kinds:
            dup.add(c)
        kinds[c] = dt
    out = []
    for c in columns if columns is not None else X.columns:
        dt = kinds.get(c)
        if dt is None:
            continue
        if isinstance(dt, np.dtype) and c not in dup:
            numeric = bool(np.issubdtype(dt, np.number))
        else:
            numeric = bool(np.issubdtype(np.asarray(X[c].iloc[:1]).dtype, np.number))
        if numeric:
            out.append(c)
    return out


def _pool_and_mi(X: Any, y_codes: np.ndarray, idx: np.ndarray, names: "list[str]", n_bins: int, p_loose: float, top_k: int) -> "tuple[list[str], dict]":
    """The pool of :func:`raw_column_pool` and the MI of its judged columns, for at least 200 rows."""
    unjudged, mi_by, p_by = _prescreen(X, y_codes, idx, names, n_bins)
    pool = set(unjudged) | {c for c, p in p_by.items() if p < p_loose}
    judged = [c for c in names if c in mi_by]
    pool |= {judged[j] for j in np.argsort(-np.asarray([mi_by[c] for c in judged]))[: int(top_k)]} if judged else set()
    return [c for c in names if c in pool], mi_by


def raw_column_pool(
    X: Any,
    y_codes: np.ndarray,
    *,
    subsample_idx: Optional[np.ndarray] = None,
    columns: Optional[Sequence[str]] = None,
    n_bins: int = DEFAULT_BINS,
    p_loose: float = DEFAULT_P_LOOSE,
    top_k: int = DEFAULT_TOP_K,
) -> "tuple[list[str], dict]":
    """``(pool, mi)``: the names of the numeric columns of ``X`` (among ``columns`` when given) that pass the marginal pre-screen, in frame order, and the MI of every judged
    column by name; every numeric column and no MI when the rows are too few to judge."""
    names = _numeric_names(X, columns)
    y = np.asarray(y_codes).ravel()
    idx = np.arange(len(y)) if subsample_idx is None else np.asarray(subsample_idx)
    if len(names) == 0 or idx.size < 200:
        return names, {}
    return _pool_and_mi(X, y, idx, names, n_bins, p_loose, top_k)


def _decision_rows(estimator: Any, X: Any) -> int:
    """Rows the FE families decide on: the fit's shared subsample, else ``fe_check_pairs_subsample_n`` capped at the frame, else every row."""
    idx = getattr(estimator, "_fe_shared_subsample_idx", None)
    if idx is not None:
        return len(idx)
    sub = int(getattr(estimator, "fe_check_pairs_subsample_n", 0) or 0)
    return min(len(X), sub) if sub > 0 else len(X)


def wide_frame_column_budget(estimator: Any, X: Any) -> int:
    """Source columns a unary family's basis may span on the decision rows: an eighth of the free memory (at most 4 GiB) over its bytes per source column, at least ``DEFAULT_TOP_K``."""
    from .._feature_engineering_mem_budget import host_share_bytes

    per_col = max(1, _decision_rows(estimator, X) * _BASIS_BYTES_PER_SOURCE_ROW)
    return max(DEFAULT_TOP_K, host_share_bytes(_WIDE_CAP_BYTES, _WIDE_SHARE) // per_col)


def _same(ref: Any, obj: Any) -> bool:
    """Whether the memo's reference ``ref`` (a weak reference, or ``None`` for ``None``) still points at ``obj``."""
    return obj is None if ref is None else ref() is obj


def _weak(obj: Any) -> Any:
    """A weak reference to ``obj`` (``None`` for ``None``): the memo checks identity without keeping a frame alive."""
    return None if obj is None else weakref.ref(obj)


def _weakrefable(obj: Any) -> bool:
    """Whether ``obj`` is ``None`` or takes a weak reference."""
    return obj is None or type(obj).__weakrefoffset__ != 0


def _memoised_pool(estimator: Any, X: Any, y: Any, names: "list[str]") -> "tuple[list[str], dict]":
    """``(pool, mi)`` of the pre-screen of ``names``, computed once per fit frame, target and column list (the unary families ask for the same pool, some of them at once, each
    with its own target array: the target is matched by its codes). The entry holds a weak reference to the frame and the subsample and is used only while they are the very
    objects asked about (an id is reused once its object dies)."""
    from .._y_encoding import encode_y_for_classif_mi

    idx = getattr(estimator, "_fe_shared_subsample_idx", None)
    y_codes = np.ascontiguousarray(np.asarray(encode_y_for_classif_mi(np.asarray(y))).ravel())
    key = (id(X), id(idx), tuple(names), y_codes.dtype.str, hash(y_codes.tobytes()))
    with _POOL_MEMO_LOCK:
        hit = _POOL_MEMO.get(key)
        if hit is not None and _same(hit[0], X) and _same(hit[1], idx) and np.array_equal(hit[2], y_codes):
            return hit[3], hit[4]
        pool, mi = raw_column_pool(X, y_codes, subsample_idx=idx, columns=names)
        if _weakrefable(X) and _weakrefable(idx):  # an object without weak references is not remembered: the next call screens again
            _POOL_MEMO[key] = (_weak(X), _weak(idx), y_codes, pool, mi)
            while len(_POOL_MEMO) > _POOL_MEMO_SIZE:
                _POOL_MEMO.popitem(last=False)  # evict-ok: a dropped pool is screened again (the per-column memo answers most of it)
    return pool, mi


def restrict_to_shape_pool(estimator: Any, X: Any, y: Any, cols: "Optional[Sequence[str]]") -> "Optional[list[str]]":
    """``cols`` (``None`` = every numeric raw column) narrowed to the pre-screen pool when ``estimator.fe_shape_pool == "relevant"``; under ``"all"`` returned unchanged while the
    family's basis fits the memory (:func:`wide_frame_column_budget`), else the pool cut to the columns of highest MI that fit.

    Called by the unary shape and scorer-variant families; the pre-screen runs on the fit's shared row subsample."""
    relevant = str(getattr(estimator, "fe_shape_pool", "all")) == "relevant"
    budget = 0 if relevant else wide_frame_column_budget(estimator, X)
    if not relevant and (len(cols) if cols is not None else int(X.shape[1])) <= budget:
        return None if cols is None else list(cols)
    names = _numeric_names(X, cols)
    pool, mi = _memoised_pool(estimator, X, y, names)
    if relevant or len(pool) <= budget:
        if not relevant:
            log_throttle(logger, "wide_frame_pool", logging.INFO, "a unary family's basis over %d columns exceeds the memory: it runs on the %d pre-screen pool columns", len(names), len(pool))
        return pool
    ranked = sorted(pool, key=lambda c: -mi.get(c, np.inf))[:budget]  # unjudged (non-finite) columns first, as the pool keeps them unconditionally
    chosen = set(ranked)
    log_throttle(logger, "wide_frame_pool", logging.INFO, "a unary family's basis over %d columns exceeds the memory: it runs on the %d pool columns of highest MI (pool %d)", len(names), budget, len(pool))
    return [c for c in pool if c in chosen]


__all__ = ["marginal_mi_pvalues", "raw_column_pool", "wide_frame_column_budget"]
__all__ += ["restrict_to_shape_pool"]
