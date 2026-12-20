"""Format-agnostic frame operations for the MRMR FE seam.

The FE families historically took a pandas ``X`` and skipped outright on polars (``isinstance(X, pd.DataFrame)`` guards), so a polars-native suite ran with most
of the FE arsenal silently disabled. These helpers let the shared FE seam (``fe_decide_on_subsample`` + the per-family append sites) operate on pandas / polars
/ ndarray uniformly, WITHOUT a whole-frame ``to_pandas()`` copy: row-subsampling and column-appending are done natively per framework, and only the small
decision subsample is materialised.

Row subsampling returns a pandas frame because the family DECISION bodies are still pandas-native internally; that copy is
bounded by the subsample size (~30k rows), NOT the full frame, and is shared across a whole FE step. Full-n column APPEND
stays in the source framework (polars ``hstack`` / pandas ``concat``), so a 100+ GB frame is never duplicated.
"""
from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import gather_frame_columns_into, stack_columns

import logging
import threading
import weakref
from typing import Any
from collections.abc import Iterable, Iterator

logger = logging.getLogger(__name__)

import numpy as np
from mlframe.utils.log_throttle import log_throttle
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

try:
    import pandas as pd
except ImportError:  # pragma: no cover - pandas is a hard dep in practice
    pd = None
try:
    import polars as pl
except ImportError:
    pl = None  # type: ignore[assignment]


def is_pandas(X: Any) -> bool:
    """True iff ``X`` is a pandas DataFrame (safe when pandas itself failed to import)."""
    return pd is not None and isinstance(X, pd.DataFrame)


def is_polars(X: Any) -> bool:
    """True iff ``X`` is a polars DataFrame (safe when polars itself failed to import)."""
    return pl is not None and isinstance(X, pl.DataFrame)


def fe_columns(X: Any) -> list[str]:
    """Column names for a pandas / polars frame (list of str)."""
    if is_pandas(X):
        return [str(c) for c in X.columns]
    if is_polars(X):
        return list(X.columns)
    raise TypeError(f"fe_columns: unsupported frame type {type(X)!r}")


def _column_lookup_errors() -> tuple:
    """What a direct column lookup of a pandas frame raises when it cannot answer (evaluated only when a lookup failed, so pandas is not imported by this module)."""
    import pandas as pd

    return (LookupError, TypeError, ValueError, AttributeError, pd.errors.InvalidIndexError)


def _frame_getitem() -> Any:
    """``pandas.DataFrame.__getitem__`` (imported when first asked, so this module does not import pandas)."""
    import pandas as pd

    return pd.DataFrame.__getitem__


#: Attribute of a pandas frame that holds its column memo (``(columns index, blocks tuple, {label: (array, block, block values) | None})``), read by :func:`_column_memo`.
_COLUMN_MEMO_ATTR = "_mlframe_column_arrays"
_NOT_SEEN = object()


def enable_column_memo(X: Any) -> Any:
    """Give the pandas frame ``X`` (a working copy the fit owns) a column memo for :func:`_pandas_column_array`; returns ``X``. Only such frames get one, so no memo pins the blocks of a
    caller's frame after the caller changes it in place."""
    if is_pandas(X):
        object.__setattr__(X, _COLUMN_MEMO_ATTR, (None, None, {}))
    return X


def _column_memo(X: Any) -> "dict | None":
    """The ``{label: (backing array, its block, the block's values) | None}`` memo of a frame given one by :func:`enable_column_memo` (``None`` for any other frame), valid while the frame keeps the
    same column index and the same tuple of blocks.

    Held in the frame's own ``__dict__`` (dropped with the frame; neither ``copy`` nor pickling carries it). An insert, a delete, a rename, a replaced column or an in-place operation that rebuilds
    the manager gives a new index or blocks tuple and so a new memo; a copy-on-write set that swaps a block's values is caught per entry by the caller. The fit reads about 150000 columns of a
    10000-column frame through :func:`_pandas_column_array`, a label lookup and a manager read each (4.5 us against 2 us from the memo)."""
    entry = X.__dict__.get(_COLUMN_MEMO_ATTR)
    if entry is None:
        return None
    mgr = X._mgr
    cols, blocks = mgr.axes[0], mgr.blocks
    if entry[0] is not cols or entry[1] is not blocks:
        entry = (cols, blocks, {})
        object.__setattr__(X, _COLUMN_MEMO_ATTR, entry)
    memo: "dict | None" = entry[2]
    return memo


def _pandas_column_array(X: Any, c: Any) -> Any:
    """Backing array of pandas column ``c`` (an ndarray or an extension array) without building a Series, or ``None`` when the column is absent, its name is duplicated or the frame
    has no direct accessor. ``X[c]`` constructs a Series on every call (30 us with pandas 3, 40 us with ``.to_numpy()``); the FE families read columns about 90000 times in a 100000 x 100 fit.
    """
    try:
        if type(X).__getitem__ is not _frame_getitem():  # a frame class that reads its columns its own way is read through that override
            return None
        memo = _column_memo(X)
        if memo is None:  # a frame the fit does not own: no memo is pinned to it
            i = X.columns.get_loc(c)
            return X._get_column_array(i) if type(i) is int else None
        hit = memo.get(c, _NOT_SEEN)
        if hit is not _NOT_SEEN:
            if hit is None:
                return None
            arr, blk, vals = hit
            if blk.values is vals:  # the block still holds the array the view was taken from (a copy-on-write set swaps it)
                return arr
        i = X.columns.get_loc(c)
        if type(i) is not int:
            memo[c] = None
            return None
        arr = X._get_column_array(i)
        blk = X._mgr.blocks[X._mgr.blknos[i]]
        memo[c] = (arr, blk, blk.values)
        return arr
    except _column_lookup_errors():  # best-effort: absent or unhashable name, a non-unique index or a frame without the accessor; the caller then reads ``X[c]``
        return None


#: Rows per tile of :func:`fe_stack_columns`: 1024 rows of a few hundred float32 columns stay inside the second-level cache.
_STACK_TILE_ROWS = 1024


def fe_stack_columns(columns: "list[np.ndarray]", dtype: Any, out: "np.ndarray | None" = None) -> np.ndarray:
    """The ``(n, k)`` C-ordered matrix whose column ``j`` is ``columns[j]`` cast to ``dtype`` (``np.column_stack`` of the casts), filled in row tiles.

    Writing one whole column after another walks the destination with a stride of ``k`` values, a cache line per element: 483 ms for 170 columns of 100000 float32 rows, 77 ms in
    tiles of 1024 rows (each tile of the destination stays in cache while every column's slice of it is written). ``out`` (an ``(n, k)`` array of ``dtype``) is filled when given.
    """
    k = len(columns)
    n = int(columns[0].shape[0]) if k else 0
    mat = np.empty((n, k), dtype=dtype) if out is None else out
    if k == 1:
        mat[:, 0] = columns[0]
        return mat
    # columns that are views of one row-major frame matrix (a frame built from a 2-D array) go in one parallel gather per matrix: the tile loop below still read them a cache line per element
    rest = gather_frame_columns_into(columns, mat)
    for r0 in range(0, n, _STACK_TILE_ROWS):
        r1 = min(n, r0 + _STACK_TILE_ROWS)
        for j in rest:
            mat[r0:r1, j] = columns[j][r0:r1]
    return mat


def fe_stack_rows(columns: "list[np.ndarray]", dtype: Any) -> np.ndarray:
    """The ``(k, n)`` C-ordered matrix whose row ``j`` is ``columns[j]`` cast to ``dtype`` (each row a contiguous copy of one column), filled in tiles of rows of the source.

    The columns of a frame built from an ``(n, k)`` array are strided views of it, so copying one whole column after another reads a cache line per element (1.1 ms per column of 100000
    float32 rows, 102 columns: 121 ms); in tiles every column's slice of the same source rows is read while they are in cache."""
    k = len(columns)
    n = int(columns[0].shape[0]) if k else 0
    mat = np.empty((k, n), dtype=dtype)
    for r0 in range(0, n, _STACK_TILE_ROWS):
        r1 = min(n, r0 + _STACK_TILE_ROWS)
        for j in range(k):
            mat[j, r0:r1] = columns[j][r0:r1]
    return mat


def fe_std_below(a: np.ndarray, tol: float = 1e-12) -> bool:
    """``float(np.std(a)) < tol`` for a small ``tol`` (the "this column is constant" test of the FE families), without the standard deviation when the range settles it.

    With one value at the minimum and one at the maximum the standard deviation is at least ``range / sqrt(2 n)``, so a range above ``1e6 * tol`` cannot go with a standard deviation
    below ``tol`` for any column that fits in memory: two reductions instead of the four passes and two temporaries of ``np.std`` (0.14 ms -> 0.03 ms at 100000 rows; the families ask
    this several thousand times a fit). A NaN in ``a`` makes the range test fail, so the answer is then ``np.std``'s (False)."""
    if a.size and float(np.max(a)) - float(np.min(a)) > 1e6 * tol:
        return False
    return bool(float(np.std(a)) < tol)


def fe_numpy_blocks(X: Any) -> "list[tuple[np.ndarray, np.ndarray]] | None":
    """``[(positions, M), ...]``: each numpy-backed block of the pandas frame ``X`` as the ``(n_rows, k)`` view ``M`` whose column ``q`` is the frame's column ``positions[q]`` (the array
    :func:`fe_column_values` reads for it). Extension-array columns (categoricals, nullable, arrow) are in no block. ``None`` when ``X`` is not a pandas frame, reads its columns through
    its own ``__getitem__``, or has no readable block manager. A frame of a few wide blocks is read a block at a time instead of one lookup per column (10000 of them in a 10000-column frame)."""
    if not is_pandas(X) or type(X).__getitem__ is not _frame_getitem():
        return None
    try:
        out = []
        for b in X._mgr.blocks:
            v = b.values
            if type(v) is np.ndarray and v.ndim == 2:
                out.append((np.asarray(b.mgr_locs.as_array, dtype=np.int64), v.T))
        return out
    except AttributeError:  # best-effort: a pandas without the block manager API; the caller then reads column by column, with the same bytes
        return None


def fe_column_values(X: Any, c: Any) -> np.ndarray:
    """``X[c].to_numpy()`` of a pandas frame: the column's values as a read-only view of the frame's block when it is numpy-backed."""
    arr = _pandas_column_array(X, c) if is_pandas(X) else None
    if type(arr) is np.ndarray:
        out: np.ndarray = arr.view()
        out.flags.writeable = False
        return out
    return np.asarray(X[c].to_numpy())


def fe_column_dtype(X: Any, c: Any) -> Any:
    """``X[c].dtype`` of a pandas frame read from the column's backing array: ``X[c]`` builds a Series and boxes its name through the column index (67 us per call with an arrow-string
    index), and the stages that walk every column of a 10000-column frame read about 20000 dtypes each."""
    arr = _pandas_column_array(X, c)
    return X[c].dtype if arr is None else arr.dtype


def fe_numeric_names(X: Any, names: Iterable[Any]) -> list:
    """``[nm for nm in names if nm in X.columns and is_numeric_dtype(fe_column_dtype(X, nm))]`` of a pandas frame, read from its dtype table once: one numeric check per distinct dtype and
    a dictionary lookup per name (the per-name form cost 11 us a name, 0.11 s a pass over 10000 columns, twice in the retention tail). A frame with repeated labels keeps the per-name form."""
    import pandas as pd

    names = list(names)
    cols = X.columns
    if not cols.is_unique:
        return [nm for nm in names if nm in cols and pd.api.types.is_numeric_dtype(fe_column_dtype(X, nm))]
    dtypes = dict(zip(cols.tolist(), X.dtypes.tolist()))
    numeric: dict = {}
    out = []
    for nm in names:
        try:
            dt = dtypes.get(nm)
        except TypeError:  # an unhashable name is no label of the frame
            continue
        if dt is None:
            continue
        flag = numeric.get(dt)
        if flag is None:
            flag = numeric[dt] = bool(pd.api.types.is_numeric_dtype(dt))
        if flag:
            out.append(nm)
    return out


def fe_column_array(X: Any, c: Any) -> Any:
    """The backing array of pandas column ``c`` (an ndarray, or an extension array such as a ``Categorical``), ``X[c].array``-like but without the Series; ``X[c]`` itself when the frame
    has no direct accessor for it (a duplicated name, a non-pandas frame), so the caller's fallback reads the same object it read before."""
    arr = _pandas_column_array(X, c) if is_pandas(X) else None
    return X[c] if arr is None else arr


def fe_column_is_numeric(X: Any, c: Any) -> bool:
    """``c in X.columns and pd.api.types.is_numeric_dtype(X[c])`` of a pandas frame, read from the column's dtype alone."""
    arr = _pandas_column_array(X, c)
    if arr is None:
        if c not in X.columns:
            return False
        s = X[c]
        return bool(getattr(s, "ndim", 1) == 1 and pd.api.types.is_numeric_dtype(s))
    if type(arr) is np.ndarray:
        return arr.dtype.kind in "biufc"
    return bool(pd.api.types.is_numeric_dtype(arr.dtype))


def fe_is_numeric_col(X: Any, c: str) -> bool:
    """Whether column ``c`` of ``X`` is a numeric (incl. bool) scalar column, for pandas or polars, without raising on
    categorical / string columns. Duplicate-named pandas columns (``X[c]`` -> 2D) are treated as non-numeric (ambiguous)."""
    if is_pandas(X):
        return fe_column_is_numeric(X, c)
    if is_polars(X):
        if c not in X.columns:
            return False
        dt = X.schema[c]
        return True if dt.is_numeric() else dt == pl.Boolean
    raise TypeError(f"fe_is_numeric_col: unsupported frame type {type(X)!r}")


def _prefetch_lazy_rows(X: Any, idx: np.ndarray) -> None:
    """Gather the rows ``idx`` of the pending lazy engineered columns of the pandas frame ``X`` on a thread pool, before the frame is cut: the cut reads them one after another and replays each at the full row count."""
    from . import _lazy_engineered as lazy

    if not lazy.STATS["created"]:
        return
    names = [name for name, dtype in X.dtypes.items() if isinstance(dtype, lazy.LazyEngineeredDtype)]
    if names:
        lazy.prefetch_columns(X, names, rows=idx)


def fe_subsample_to_pandas(X: Any, idx: np.ndarray) -> Any:
    """Row-subsample ``X`` at integer positions ``idx`` and return a PANDAS frame (index reset).

    Only the subsample is materialised, so on a 100+ GB frame this copies ~len(idx) rows, never the whole frame - and it runs on CPU (host), where the frame lives.
    polars is gathered natively then bridged to pandas (the family decision bodies are pandas-native); pandas uses ``.iloc``. Numeric precision is NOT re-cast here:
    FE precision is governed by the existing ``MLFRAME_CRIT_DTYPE_RELAXED`` knob (``_crit_np_dtype()`` - f32-relaxed default), which the family bodies already
    consult at their ``.to_numpy`` boundary; a subsample-level cast would only lose precision without saving work while those bodies upcast to f64 (see the bench +
    Open-work-items note on the matrix-native plane).
    """
    if is_pandas(X):
        _prefetch_lazy_rows(X, idx)
        return X.iloc[idx].reset_index(drop=True)
    if is_polars(X):
        # X[idx] gathers rows natively; to_pandas on the small subsample is the cheap correct bridge for the pandas-native
        # family decision. Numeric columns become numpy-backed (nulls -> NaN), matching the densified pandas path.
        return X[np.asarray(idx)].to_pandas()
    raise TypeError(f"fe_subsample_to_pandas: unsupported frame type {type(X)!r}")


class _FrameColumns(dict):
    """``{name: 1-D array}`` of columns taken from a pandas frame, remembering the frame: appending them to another pandas frame concatenates the frame's own columns (copy-on-write sharing) instead of copying the read-only views."""

    source: Any = None


def _is_lazy_engineered(arr: Any) -> bool:
    """Whether ``arr`` is an engineered column replayed on demand (it moves between frames as it is, so the values are not computed by the move)."""
    from ._lazy_engineered import LazyEngineeredColumn

    return isinstance(arr, LazyEngineeredColumn)


def fe_extract_columns(X: Any, names: Iterable[str]) -> dict[str, np.ndarray]:
    """Extract the named columns of ``X`` (pandas / polars) as ``{name: 1d numpy array}`` - per-column views, no
    whole-frame copy. Used to move engineered columns off an augmented frame for a native re-append onto another frame."""
    out = _FrameColumns()
    out.source = X if is_pandas(X) else None
    for nm in names:
        if is_pandas(X):
            arr = _pandas_column_array(X, nm)
            out[nm] = arr if _is_lazy_engineered(arr) else fe_column_values(X, nm)
        elif is_polars(X):
            out[nm] = X[nm].to_numpy()
        else:
            raise TypeError(f"fe_extract_columns: unsupported frame type {type(X)!r}")
    return out


# Eager polars->pandas materialisation is bounded to frames under this size (CLAUDE.md eager-conversion rule); a larger
# polars frame must not be whole-frame-copied to pandas, so the few OOF / cross-row FE families that genuinely need the
# full frame (no closed-form subsample-replay) skip above it rather than double peak RAM on a 100+ GB frame.
FE_EAGER_MATERIALIZE_MAX_BYTES = 2 * 1024**3


def rows_by_engineered_col(scores: Any, names: Iterable[str]) -> dict:
    """``{engineered column: its row of scores as a dict}`` for the columns ``names`` (the last row of a repeated name, as a dict comprehension over the rows).

    The recipe builders looked up the few appended columns in a dict of EVERY scored (column, basis, degree) row built with ``iterrows``, one Series a row: 1.5 s
    of one thread for the adaptive-degree scores of a 100000 x 1000 fit. Only the rows of ``names`` are converted here, in one ``to_dict("records")``."""
    wanted = {str(n) for n in names}
    if scores is None or len(scores) == 0 or "engineered_col" not in scores.columns or not wanted:
        return {}
    col = scores["engineered_col"].astype(str)
    sub = scores.loc[col.isin(wanted).to_numpy()]
    return {str(r["engineered_col"]): r for r in sub.to_dict("records")}


def fe_n_rows(X: Any) -> int:
    """Row count of a pandas / polars frame."""
    if is_pandas(X):
        return int(X.shape[0])
    if is_polars(X):
        return int(X.height)
    raise TypeError(f"fe_n_rows: unsupported frame type {type(X)!r}")


def fe_column_blocks(X: Any, names: "Iterable[str] | None" = None, budget_bytes: int = 256 * 1024 * 1024, dtype: Any = np.float32) -> "Iterator[tuple[list[str], np.ndarray]]":
    """Blocks of numeric columns of a pandas / polars frame as C-contiguous ``(columns, rows)`` arrays of ``dtype``, each block within ``budget_bytes`` (at least one column).

    The one reading seam for a frame that may not fit in memory: nothing but the current block is ever held, a column goes frame -> block with a single cast-and-copy (a polars float32
    column is a zero-copy view first), and the rows of a block are contiguous per column, which is the layout the device kernels and the code coders read. ``names`` defaults to every numeric column.
    """
    cols = [c for c in (fe_columns(X) if names is None else names) if fe_is_numeric_col(X, c)]
    n = fe_n_rows(X)
    per_col = max(1, n) * np.dtype(dtype).itemsize
    step = max(1, int(budget_bytes) // per_col)
    for c0 in range(0, len(cols), step):
        part = cols[c0 : c0 + step]
        block = np.empty((len(part), n), dtype=dtype)
        for k, c in enumerate(part):
            block[k] = fe_column_values(X, c) if is_pandas(X) else X[c].to_numpy()
        yield part, block


def fe_numeric_float32_view(X: Any) -> Any:
    """Pandas copy of the numeric columns of a polars frame, stored float32, built one column block at a time.

    Half the memory of ``to_pandas`` on a wide numeric frame, because the double copy of the whole frame never exists:
    only one block is alive besides the result. Non-numeric columns are left out. Used by the families that must read
    a large polars frame but need only its numeric columns (see audit row 28).
    """
    num = [c for c in X.columns if X[c].dtype.is_numeric()]
    mat = np.empty((len(num), X.height), dtype=np.float32)  # (columns, rows): each column contiguous, the frame below is a transposed view of it
    for k, c in enumerate(num):
        mat[k] = X[c].to_numpy()
    return pd.DataFrame(mat.T, columns=num, index=pd.RangeIndex(X.height), copy=False)


def fe_polars_exceeds(X: Any, max_bytes: int = FE_EAGER_MATERIALIZE_MAX_BYTES) -> bool:
    """True iff ``X`` is a polars frame whose in-memory size exceeds ``max_bytes`` (so an eager ``to_pandas`` would be a
    large whole-frame copy). pandas / ndarray return False (already pandas, or their family avoids the copy)."""
    if is_polars(X):
        try:
            return int(X.estimated_size()) > int(max_bytes)
        except Exception as e:
            log_throttle(logger, "_fe_frame_ops.fe_polars_exceeds", logging.WARNING, "fe_polars_exceeds: estimated_size() failed, treating frame as within budget: %s", e)
            return False
    return False


def fe_to_pandas(X: Any) -> Any:
    """Return a pandas frame for ``X`` (identity for pandas, ``.to_pandas()`` for polars).

    ONLY for the rare full-n FE fallback paths (subsample disabled / partial recipe coverage / unexpected family shape), which historically re-ran the pandas-native
    family on the whole frame anyway. On the normal subsampled path this is never called, so a 100+ GB frame is not converted in steady state.
    """
    if is_pandas(X):
        return X
    if is_polars(X):
        return X.to_pandas()
    return X


def fe_drop_columns(X: Any, names: Iterable[str]) -> Any:
    """``X`` without the columns ``names`` (those present), for a pandas or a polars frame; ``X`` itself when there is nothing to drop."""
    present = set(fe_columns(X))
    drop = [c for c in names if c in present]
    if not drop:
        return X
    return X.drop(columns=drop) if is_pandas(X) else X.drop(drop)


def fe_frame_from_columns(cols: dict, index: Any) -> "pd.DataFrame":
    """A pandas frame over the column arrays of ``cols`` (``name -> 1-D array``, in dict order) WITHOUT copying them: the frame holds the arrays themselves (one block per column).

    ``pd.DataFrame(dict)`` consolidates the columns into blocks, which copies every array once and, with mixed dtypes, about twice more (an extra-basis frame of 30000 x 5100 legs peaked at 3.9 GB for a 0.94 GB result).
    The caller hands the arrays over: they must not be modified through other references afterwards. A read-only array (a view of another frame's block) is copied, so the frame never shares memory it cannot write.
    """
    return pd.DataFrame({name: (arr if getattr(arr, "flags", None) is None or arr.flags.writeable else arr.copy()) for name, arr in cols.items()}, index=index, copy=False)


_APPENDED_FROM: "dict[int, tuple[weakref.ref, tuple, Any, object]]" = {}  # id(child) -> (child ref, appended names, appended frame, parent token)
_FRAME_TOKENS: "dict[int, tuple[weakref.ref, _FrameToken]]" = {}


class _FrameToken:
    """Stands for one frame after it is gone: ``parent`` is the token of the frame it was appended to and ``names`` the appended columns (no data is held)."""

    __slots__ = ("names", "parent")

    def __init__(self) -> None:
        self.parent: "_FrameToken | None" = None
        self.names: tuple = ()


def frame_token(frame: Any) -> "_FrameToken | None":
    """A unique object standing for ``frame`` that outlives it (``None`` when ``frame`` cannot be weakly referenced).

    A cache that kept a frame's result can match the frame's children by this token after the frame itself is gone: the fit rebinds ``X`` to the
    frame with appended columns, which drops the parent before the child is read."""
    key = id(frame)

    def _drop(_ref: Any, key: int = key) -> None:
        """Forget the token of a collected frame (its holders keep the object itself)."""
        with _APPENDED_LOCK:
            cur = _FRAME_TOKENS.get(key)
            if cur is not None and cur[0] is _ref:
                _FRAME_TOKENS.pop(key, None)

    try:
        ref = weakref.ref(frame, _drop)  # made before the lock: ``frame`` is alive here, so its callback cannot run; an unused ref dies without calling it
    except TypeError:
        return None
    with _APPENDED_LOCK:
        hit = _FRAME_TOKENS.get(key)
        if hit is not None and hit[0]() is frame:
            return hit[1]
        token = _FrameToken()
        _FRAME_TOKENS[key] = (ref, token)
    return token
_APPENDED_LOCK = threading.RLock()  # reentrant: a collection inside a locked block runs the weakref callbacks of other frames, which take it on the same thread


def _note_appended(child: Any, parent: Any, names: Iterable[str], added: Any = None) -> None:
    """Remember that the pandas frame ``child`` is ``parent`` with the columns ``names`` appended at the end, and the small frame ``added`` that holds exactly those columns (the frame and its parent held weakly,
    ``added`` as long as the entry lives; the entry goes when ``child`` does).

    ``added`` lets a reader take rows of the appended columns without touching ``child``: the first column selection of a freshly concatenated frame makes pandas rebuild its block bookkeeping,
    which costs a tenth of a second at 1000 columns and more with hundreds of extension blocks."""
    key = id(child)

    def _drop(_ref: Any, key: int = key) -> None:
        """Forget the entry of a collected frame."""
        with _APPENDED_LOCK:
            _APPENDED_FROM.pop(key, None)

    try:
        entry = (weakref.ref(child, _drop), tuple(names), added, frame_token(parent))
        child_token = frame_token(child)
        if child_token is not None:
            child_token.parent, child_token.names = entry[3], entry[1]
    except TypeError:  # not weakly referenceable: no lineage
        logger.debug("_note_appended: %s cannot be weakly referenced; no appended-column lineage is recorded", type(child).__name__)
        return
    with _APPENDED_LOCK:
        _APPENDED_FROM[key] = entry


def appended_lineage(child: Any) -> "tuple[object, tuple, Any] | None":
    """``(token of the parent frame, appended column names, frame of the appended columns or None)`` when ``child`` was made by :func:`fe_append_columns`, the parent alive or not, else ``None``."""
    with _APPENDED_LOCK:
        entry = _APPENDED_FROM.get(id(child))
    if entry is None or entry[0]() is not child or entry[3] is None:
        return None
    return entry[3], entry[1], entry[2]


@fe_timed("stage:append_columns")
def fe_append_columns(X: Any, cols: dict[str, np.ndarray]) -> Any:
    """Append engineered numpy columns ``{name: 1d-array}`` to ``X`` in ITS OWN framework (no whole-frame conversion).

    pandas -> ``concat`` (aligned on X.index); polars -> ``with_columns`` (native, zero-copy per Series); ndarray -> horizontal stack. On pandas without
    copy-on-write the ``concat`` copies every existing column too, not just the new ones. A shallow-copy-and-assign variant shares the base but did not win end to
    end (fragmentation; see ``_benchmarks/bench_fe_append_columns.py`` and ``_benchmarks/ab_fe_append_columns_e2e.py``).
    """
    if not cols:
        return X
    if is_pandas(X):
        # no consolidation: ``pd.DataFrame(dict)`` copies the columns into blocks (at 1000000 rows the engineered columns of the replay, several hundred of 8 MB, took 2.6 GB twice over); the
        # frame of ``fe_frame_from_columns`` holds the arrays themselves and the concat shares them, so the columns exist once
        src = getattr(cols, "source", None)
        if src is not None and src.index.equals(X.index) and not src.columns.duplicated().any():
            # the columns are views of ``src``'s blocks (read-only): the frame's own columns are shared under copy-on-write, where wrapping the views would copy each one
            added = src[list(cols)]
        else:
            added = fe_frame_from_columns(cols, X.index)
        out = pd.concat([X, added], axis=1)
        _note_appended(out, X, list(cols), added)
        return out
    if is_polars(X):
        return X.with_columns([pl.Series(name, np.asarray(vals)) for name, vals in cols.items()])
    if isinstance(X, np.ndarray):
        extra = stack_columns([np.asarray(v) for v in cols.values()])
        return np.hstack([X, extra])
    raise TypeError(f"fe_append_columns: unsupported frame type {type(X)!r}")
