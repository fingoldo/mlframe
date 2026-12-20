"""``MRMR`` top-level helpers: histogram, fingerprint/hash, replay, chunker.

Split out of ``mrmr.py`` to keep the parent below the 1k-line monolith threshold. Behaviour preserved bit-for-bit; the parent re-exports every moved symbol so
historical ``from mlframe.feature_selection.filters.mrmr import histogram`` (and the other moved names) imports continue to resolve.

What lives here:
  - ``histogram`` (astropy histogram with np.histogram fallback)
  - ``_canonicalise_dtype_str``
  - ``_mrmr_compute_y_fingerprint_sample`` / ``_mrmr_compute_x_fingerprint``
  - ``_hashable_params_signature`` / ``_content_array_signature``
  - ``_target_to_numpy_values`` / ``_target_name_signature``
  - ``_full_y_content_hash`` / ``_replay_fitted_state``
  - ``_lazy_chunks``

``_replay_fitted_state`` takes ``target: MRMR, source: MRMR`` only as a string annotation (``from __future__ import annotations`` is active in the parent and
inherited here), so it does not need the class at import time - only at runtime.
"""
from __future__ import annotations

from typing import cast
import hashlib

from ._content_hasher import new_content_hasher
from uuid import uuid4
import logging
from itertools import islice
from typing import TYPE_CHECKING, Any

import numpy as np
from mlframe._finite import all_finite
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
import pandas as pd
from mlframe.utils.log_throttle import log_throttle

from mlframe._dtype_canon import canonicalise_dtype

# Not used directly in this module - load-bearing for import ORDER. This module is reached via filters/mrmr/__init__.py -> _legacy.py (circular: _legacy does
# ``from .mrmr import MRMR`` back into the package being loaded). Forcing wrappers.RFECV to resolve HERE, before that circular re-entry, keeps a working import
# order; removing it in a ruff "unused import" sweep let a different external entry point (importing RFECV directly) trigger the circular mrmr<->_legacy re-entry
# first instead, which crashed the interpreter natively deep in the C-extension init chain. Restored with a suppression comment rather than re-deleted - see
# CLAUDE.md's project-wide-rewrite-without-review incident.
from mlframe.feature_selection.wrappers import RFECV  # noqa: F401

from mlframe.feature_engineering.numerical import histogram  # noqa: F401 -- re-exported for mrmr/__init__.py
from mlframe.feature_engineering.shared import (  # noqa: F401 -- re-exported for mrmr/__init__.py
    resolve_astropy_histogram as _resolve_astropy_histogram,
)

if TYPE_CHECKING:
    from .mrmr import MRMR


logger = logging.getLogger(__name__)

# One sampling rule for both fingerprints. 10 positions collided on frames differing only away from those cells (an outlier clip preserving min/median/max rows);
# 1024 strided positions stay O(1) in n_rows while making a content collision astronomically unlikely.
_CELL_SAMPLE_POSITIONS = 1024


# Cross-target identity cache for MRMR.fit. A prod log showed MRMR running 88 min on the SAME X for two composite targets (raw y + a monotonic-residual variant) -
# both calls returned identity (no features dropped, no engineered features added). The second 88 min was pure loss because the result was already determined by
# the first call. With ``mrmr_skip_when_prior_was_identity=True``, subsequent fits on the same X-fingerprint short-circuit to identity output without running
# screen / FE / Hermite.
#
# X-fingerprint: blake2b hash of (sorted col names, n_rows, canonical dtypes + optional sample-content). Cheap to compute. Process-level cache, not persisted
# across processes. Reads / writes are guarded by ``_MRMR_IDENTITY_FP_LOCK`` so concurrent fits (multi-target parallel discovery in future / external joblib
# threading) do not race on the dict mutation.
import threading as _threading

_MRMR_IDENTITY_FP_CACHE: dict[str, bool] = {}
_MRMR_IDENTITY_FP_LOCK = _threading.Lock()
#: Most entries the process-wide identity cache keeps; the oldest are dropped first (it was unbounded: one entry per distinct (X, y, params) of a long-lived process).
_MRMR_IDENTITY_FP_CACHE_MAX = 4096


def identity_cache_put(cache: dict, key: str, value: Any) -> None:
    """Store ``value`` under ``key`` and drop the oldest entries beyond ``_MRMR_IDENTITY_FP_CACHE_MAX`` (insertion order); the caller holds ``_MRMR_IDENTITY_FP_LOCK``."""
    cache.pop(key, None)  # a re-store moves the entry to the newest position
    cache[key] = value
    while len(cache) > _MRMR_IDENTITY_FP_CACHE_MAX:
        cache.pop(next(iter(cache)))

# ---------------------------------------------------------------------------------------------------------------
# Layer 3 pre-batch: threshold for the dispatch_batch_pair_mi_chunked pre-fill path in _run_fe_step.
#
# * _MRMR_BATCH_PRECOMPUTE_MIN_PAIRS: smallest pair count where the dispatcher overhead amortises. Below this the per-pair joblib path is competitive (and avoids
#   a redundant numba.cuda first-call compile when no GPU speedup would materialise).
#
# There is deliberately NO pool-size cap here. A flat ``_MRMR_BATCH_PRECOMPUTE_MAX_K=200`` ceiling forced any wider pool onto a ~35s/pair legacy joblib fallback -
# a realistic several-hundred-column production pool (well within normal use) fell off a catastrophic-runtime cliff. The batch path now enumerates pairs via
# ``dispatch_batch_pair_mi_chunked`` (see ``batch_pair_mi_gpu.py``), which processes the C(k,2) pair space in RAM-bounded row-block chunks instead of
# materialising it all at once, so it is always the path taken for pool sizes up to whatever ``sis_screen_threshold`` (Gate A, ``_mrmr_sis_screen.py``) lets
# through - at true extreme width (10^5+ raw columns) an exhaustive C(k,2) sweep is fundamentally intractable regardless of implementation, which is exactly what
# that separate front-gate exists to bound.
_MRMR_BATCH_PRECOMPUTE_MIN_PAIRS = 8


# Was a hand-kept copy of the training-side table, duplicated to dodge the mrmr -> training import cycle. The rule now lives in a leaf module both sides can
# import, which removes the cycle AND the copy; the local name stays because ``mrmr/__init__`` re-exports it.
_canonicalise_dtype_str = canonicalise_dtype


def _mrmr_compute_y_fingerprint_sample(y, max_sample: int = 1000) -> str:
    """Cheap fingerprint of y's first ``max_sample`` values. Used by the identity cache when ``mrmr_identity_cache_include_y=True`` to distinguish legitimately different targets on the same X. Sample-based to keep the cost O(max_sample) even on 4M-row y.

    T2#11 2026-05-18 ``max_sample=1000`` rationale: on a 4M-row y with ``blake2b`` of a 1000-element double buffer the hash cost is O(8KB) ~= 5us, which is well
    below the >88-min cost of a single MRMR fit (the cache hit avoids). Collision probability across distinct targets on the same X is dominated by the
    y-distribution stride pattern - 1000 evenly-spaced samples capture both the head and tail of a 4M-row y so two truly different targets reliably hash apart.
    Raise if you observe spurious cache hits across distinct targets in your data (consult the cache HIT/STORED log line for collision diagnostics).
    """
    try:
        arr = np.asarray(y).reshape(-1)
        n = arr.shape[0]
        if n == 0:
            return "yfp_empty"
        # Use first + last + n_strided sample for entropy across the whole y.
        if n <= max_sample:
            sample = arr
        else:
            step = max(1, n // max_sample)
            sample = arr[::step][:max_sample]
        # Bit-exact ``tobytes()`` instead of the prior 6-decimal round. Two truly-equal floats already produce identical bytes, so the rounding only papered over EQUIVALENT-but-not-identical inputs - which is the collision case we DON'T want to merge (regression targets with legitimate precision below 1e-6, e.g. log-returns, normalised labels).
        if not np.issubdtype(np.asarray(sample).dtype, np.number) and np.asarray(sample).dtype != bool:
            # A string/object/categorical target cannot be cast to float; hash its labels instead of disabling the cache on every fit.
            payload = "\x1f".join(map(str, np.asarray(sample).tolist())).encode("utf-8")
        else:
            payload = sample.astype(np.float64).tobytes()  # Intentional float64: fingerprint payload bytes are a cache key, so the dtype must not change
        return hashlib.blake2b(payload, digest_size=10).hexdigest()
    except Exception as e:
        # Same reasoning as the X fingerprint below, and the same fix: CPython reuses object addresses after collection, so `id(y2) == id(y1)` for a y built after the
        # first was dropped is ordinary rather than exotic -- and the identity cache then treats a different target as the one already fitted. This branch is reached
        # exactly when the code knows LEAST about y, which is the worst moment to key on an address. A never-matching token disables the cache for this call instead.
        # Warned, not debugged: the substitution silently changes which fit a caller gets, and debug is not emitted in production.
        logger.warning("_mrmr_compute_y_fingerprint: content fingerprint failed (%s); disabling the identity cache for this call.", e)
        return f"yfp_uncacheable_{uuid4().hex}"


def _mrmr_compute_x_fingerprint(X) -> str:
    """Stable per-process fingerprint of the X argument used to key the identity-cache.

    Captures column names, row count, CANONICAL dtype repr, and a 10-cell evenly-spaced content sample per column so two structurally-equivalent frames - one
    polars, one pandas - produce the SAME fingerprint while differently-content frames on the same schema produce DIFFERENT fingerprints. The cell sample mirrors
    ``_content_array_signature`` (10 evenly-spaced positions, rounded float repr, O(1) per column). On a 4M-row frame the sampling cost is O(n_cols) value reads and
    adds <1ms compared to the dtype-only path.
    """
    try:
        # Polars LazyFrame fast-path: collect_schema() once so we don't trigger six "Determining the column names of a LazyFrame requires resolving its schema"
        # PerformanceWarnings (one per X.columns / X.schema[c] access). For eager polars.DataFrame and pandas these attribute accesses are O(1) and warn-free.
        _is_lazy_polars = hasattr(X, "collect_schema") and type(X).__name__ == "LazyFrame"
        if _is_lazy_polars:
            _resolved_schema = X.collect_schema()
            cols = tuple(sorted(str(c) for c in _resolved_schema.names()))
        elif hasattr(X, "columns"):
            cols = tuple(sorted(str(c) for c in X.columns))
        elif hasattr(X, "shape"):
            cols = tuple(str(i) for i in range(X.shape[1] if X.ndim > 1 else 1))
        else:
            cols = ()
        n_rows = int(X.shape[0]) if hasattr(X, "shape") else 0
        # Polars: ``X.schema[c]`` is the canonical accessor; ``X.dtypes`` is a positional LIST so name-indexing fails. Pandas: ``X.dtypes`` is a Series indexable by
        # column name. Check ``schema`` first to route polars correctly.
        if _is_lazy_polars:
            try:
                dtypes_repr = tuple((str(c), _canonicalise_dtype_str(_resolved_schema[c])) for c in _resolved_schema.names())
            except Exception as e:
                log_throttle(logger, "mrmr_fp.dtypes_lazy", logging.WARNING, "MRMR fit fingerprint: the lazy-polars dtype fingerprint failed (%s), dtypes are left out of the key, so frames differing only in dtype share a fingerprint", e)
                dtypes_repr = ()
        elif hasattr(X, "schema") and hasattr(X, "columns"):
            try:
                dtypes_repr = tuple((str(c), _canonicalise_dtype_str(X.schema[c])) for c in X.columns)
            except Exception as e:
                log_throttle(logger, "mrmr_fp.dtypes_polars", logging.WARNING, "MRMR fit fingerprint: the polars dtype fingerprint failed (%s), dtypes are left out of the key, so frames differing only in dtype share a fingerprint", e)
                dtypes_repr = ()
        elif hasattr(X, "dtypes") and hasattr(X, "columns"):
            try:
                # ``X.dtypes`` builds a new Series on every read: read once per column it was 2.3 s of a 10000-column fit's start. With unique names the Series lists each column's dtype
                # in column order; a duplicated name looks up a Series of dtypes, which the old per-label read keeps putting into the key.
                _dts = X.dtypes
                if getattr(X.columns, "is_unique", False):
                    dtypes_repr = tuple((str(c), _canonicalise_dtype_str(d)) for c, d in zip(X.columns, _dts.tolist()))
                else:
                    dtypes_repr = tuple((str(c), _canonicalise_dtype_str(_dts[c])) for c in X.columns)
            except Exception as e:
                log_throttle(logger, "mrmr_fp.dtypes_pandas", logging.WARNING, "MRMR fit fingerprint: the pandas dtype fingerprint failed (%s), dtypes are left out of the key, so frames differing only in dtype share a fingerprint", e)
                dtypes_repr = ()
        else:
            dtypes_repr = ()
        # Cell-content sample: 1024 evenly-spaced positions per column, the SAME rule `_content_array_signature` below was raised to, and for the same reason its comment
        # records -- 10 boundary cells collided on any two frames that happened to agree there, which is exactly what an outlier clip, a winsorisation or a NaN imputation
        # produces. A preprocessing sweep holds y fixed by construction, so `mrmr_identity_cache_include_y` does not close it, and a hit here makes
        # `_fit_identity_shortcut` set `support_ = arange(n_cols)`: the selector returns "select everything" for a frame it never scored. Skip cell-sampling for
        # LazyFrame: each column read triggers a full materialisation, the cost dominates the schema-only fingerprint. The schema+dtype repr above is already
        # collision-resistant enough.
        h = new_content_hasher()  # xxh3: blake2b read the 10000 columns' 40 MB of samples at 0.13 GB/s (0.3 s of a 10000-column fit's start)
        h.update(repr((cols, n_rows, dtypes_repr)).encode())
        try:
            n_sample = min(_CELL_SAMPLE_POSITIONS, n_rows) if n_rows > 0 else 0
            if n_sample > 0 and hasattr(X, "columns") and not _is_lazy_polars:
                step = max(1, n_rows // n_sample)
                # one index array for every column: a list was converted to an index array again by each column's gather
                positions = np.asarray([i * step for i in range(n_sample) if i * step < n_rows], dtype=np.intp)
                # each column's sample goes into the hash as it is read: the repr of every sample in one tuple was a 40 MB string, 0.66 s of a 10000-column fingerprint
                sampled = _block_row_samples(X, positions)  # the samples as arrays: the hash reads their buffers, no bytes copy per column
                for j, c in enumerate(X.columns):
                    got = sampled.get(j)
                    _hash_cell_sample(h, str(c), _column_cell_sample(X, c, positions) if got is None else got)
        except Exception as e:
            logger.warning("_mrmr_compute_x_fingerprint: cell sampling failed (%s); this frame will not hit the fit cache.", e)
            h.update(uuid4().hex.encode())  # never matching: an empty sample keyed the frame on its shape alone
        return h.hexdigest()
    except Exception as e:
        # A never-matching token, NOT an id()-derived key. CPython reuses object addresses after collection, so a suite that builds a frame, fits, drops the reference and
        # builds a different frame very commonly gets `id(X2) == id(X1)` -- and `_mrmr_class` treats a stored True as licence to skip the entire fit. The fallback is
        # reached precisely when the code has LEAST information about X, which is the worst moment to key a cache on an address; disabling the cache for this call is the
        # only safe answer.
        logger.warning("_mrmr_compute_x_fingerprint: content fingerprint failed (%s); disabling the identity cache for this call.", e)
        return f"fp_uncacheable_{uuid4().hex}"


def _hashable_params_signature(params: dict) -> tuple:
    """Build a hashable tuple-of-(key, value) signature from ``get_params`` output.

    Non-hashable values (numpy arrays, callables, dicts of unhashables) fall back to content-based hashing. Used by ``MRMR._FIT_CACHE`` so two clones with the same
    constructor parameters and (X, y) share fitted state.

    CACHE-Low-2: numpy arrays are content-hashed via ``(arr.tobytes(), arr.shape, str(arr.dtype))`` instead of ``repr(v)``; ``repr`` is array-summary on numpy >= 2
    (e.g. ``array([1, ..., 4])``) so two arrays with identical content but different sizes / abbreviation behaviour produced different signatures before, defeating
    the cache.
    """
    return tuple((k, _param_signature_component(k, v)) for k, v in sorted(params.items()))


def _param_signature_component(k: str, v: Any) -> Any:
    """``v`` when hashable, a content hash for a numpy array, else its repr; a never-matching token when none of those works.

    CACHE-Low-2: numpy arrays are content-hashed (``tobytes`` + shape + dtype) so a copy hashes equal to the original. A failure yields a never-matching token, not
    id(v) (an address is reused after the object is freed) and not repr() of an array (numpy summarises large ones, so two different arrays could share it): the fit
    cache then misses, never hits wrongly.
    """
    try:
        hash(v)
        return v
    except TypeError:
        pass
    if isinstance(v, np.ndarray):
        try:
            return (v.tobytes(), v.shape, str(v.dtype))
        except Exception as e:
            logger.warning("_hashable_params_signature: content hash of %r failed (%s); the fit cache will not match it.", k, e)
            return uuid4().hex
    try:
        return repr(v)
    except Exception as e:  # best-effort: the fallback is a never-matching token, so a failure can only cost a cache hit
        logger.debug("_hashable_params_signature: repr(%r) failed, falling back to a never-matching token: %s", k, e)
        return uuid4().hex


def _block_row_samples(X: Any, positions: np.ndarray) -> dict:
    """``{column position: column[positions]}`` for the columns of a pandas frame that sit in a numpy block of a non-object dtype with at least two columns: one gather of each block's
    sampled rows instead of one per column (0.4 s of a 10000-column fingerprint, 0.33 s of its signature), along the block's contiguous axis (a row-major block by its rows, pandas' own
    block by its columns' positions). Other columns are not in the result."""
    from ._fe_frame_ops import fe_numpy_blocks

    blocks = fe_numpy_blocks(X) if isinstance(X, pd.DataFrame) else None
    out: dict = {}
    for locs, M in blocks or ():
        if M.dtype == object or len(locs) < 2 or not len(positions) or M.shape[0] <= int(positions[-1]):
            continue
        S = np.ascontiguousarray(M[positions].T) if M.flags.c_contiguous else np.ascontiguousarray(M.T[:, positions])  # row q is column locs[q]'s sample
        for q, j in enumerate(locs.tolist()):
            out[j] = S[q]
    return out


def _hash_cell_sample(h: Any, name: str, sample: Any) -> None:
    """Feed one column's name and cell sample to the hash ``h``: each part length-prefixed, so no two different (name, sample) sequences give the same stream; a sample
    that is not bytes (the per-element path of an object column, or a never-matching token) goes in as its ``repr``."""
    key = repr(name).encode()
    if isinstance(sample, np.ndarray) and sample.dtype != object:  # a block sample: its contiguous buffer is the bytes ``_column_cell_sample`` returns
        data, size, tag = np.ascontiguousarray(sample), int(sample.nbytes), b"B"
    else:
        data, tag = (sample, b"B") if isinstance(sample, bytes) else (repr(sample).encode(), b"R")
        size = len(data)
    h.update(tag + len(key).to_bytes(8, "little") + key + size.to_bytes(8, "little"))
    h.update(data)


def _column_cell_sample(X: Any, c: Any, positions: "list | np.ndarray") -> Any:
    """Bit-exact bytes of column ``c`` at ``positions`` (``repr`` of a float papered over distinct-but-near values).

    A never-matching token when the column cannot be read: an empty sample let two frames that differ only in this column
    share a fingerprint, and a shared fingerprint licenses MRMR to skip the fit.

    Non-object columns (the common case: numeric FE columns) take a fused fast path -- one fancy-index gather of every sampled position plus ONE ``.tobytes()`` call
    on the small resulting array, instead of 1024 separate ``np.asarray(scalar).tobytes()`` calls (one Python-level 0-d-array allocation + buffer read each). This
    genexpr was called 135300 times per fit on a 2M-row profile (~0.3s cumtime just for the per-position dispatch overhead, before the actual hashing even runs) --
    a fresh-array-per-position cost with no first-party loop structure to keep once the whole sampled slice can be read in one gather. Object-dtype columns (raw
    strings/categoricals) keep the per-element path: a fancy-indexed object-array slice still carries the per-element Python wrappers, and ``.tobytes()`` is not
    defined on an object ndarray at all.
    """
    try:
        if isinstance(X, pd.DataFrame):
            from ._fe_frame_ops import fe_column_values

            arr = fe_column_values(X, c)  # ``X[c].to_numpy()`` without the Series built per column
        else:
            col = X[c] if not hasattr(X, "schema") else X.get_column(c)
            arr = col.to_numpy() if hasattr(col, "to_numpy") else np.asarray(col)
        n_arr = len(arr)
        # one vectorised range test instead of a Python comparison per position (1024 per column)
        pos = np.asarray(positions, dtype=np.intp)
        valid = pos[pos < n_arr] if pos.size and int(pos.max()) >= n_arr else pos
        if not valid.size:
            return ()
        if arr.dtype != object:
            return np.ascontiguousarray(arr[valid]).tobytes()
        return tuple(np.asarray(arr[p]).tobytes() for p in valid)
    except Exception as e:
        logger.warning("_mrmr_compute_x_fingerprint: cell sample for column %r failed (%s); this frame will not hit the fit cache.", c, e)
        return uuid4().hex


def _is_named_frame(arr) -> bool:
    """True for a pandas or polars DataFrame, the containers whose whole-frame ``to_numpy()`` upcasts every column into one block."""
    return (isinstance(arr, pd.DataFrame)) or (type(arr).__name__ == "DataFrame" and str(type(arr).__module__).startswith("polars"))


def _single_block_matrix(frame) -> "np.ndarray | None":
    """The ``(n_rows, n_cols)`` numpy VIEW of a pandas frame whose columns are unique and share one numpy numeric dtype, so column ``j`` of it holds the bytes ``frame[name_j].to_numpy()``
    holds; ``None`` for any other frame, or when pandas would copy (the view is read in place of one pandas column lookup per column, never at the cost of a copy of the frame).
    """
    if not isinstance(frame, pd.DataFrame) or frame.shape[1] < 2 or not frame.columns.is_unique:
        return None
    dtypes = set(frame.dtypes)
    if len(dtypes) != 1:
        return None
    dt = next(iter(dtypes))
    if not isinstance(dt, np.dtype) or dt.kind not in "fiub":
        return None
    if getattr(getattr(frame, "_mgr", None), "nblocks", None) != 1:  # columns of one dtype in several blocks: pandas would interleave them into a new matrix
        return None
    arr = frame.to_numpy(copy=False)
    if arr.dtype != dt or arr.ndim != 2 or not np.shares_memory(arr, frame.iloc[:, -1].to_numpy()):
        return None
    return np.asarray(arr)


def _column_values(frame, name, rows=None) -> np.ndarray:
    """One column of a pandas / polars frame as a numpy array, optionally only at positional ``rows``; categoricals come back as codes."""
    if isinstance(frame, pd.DataFrame):
        from ._fe_frame_ops import fe_column_array

        arr = fe_column_array(frame, name)  # the backing array: ``frame[name]`` built a Series per column
        if type(arr) is np.ndarray:
            return arr if rows is None else arr[rows]
        if isinstance(arr, pd.Categorical):
            codes = arr.codes
            return np.asarray(codes if rows is None else codes[rows])
        col = frame[name]
        if rows is not None:
            col = col.iloc[rows]
        if isinstance(col.dtype, pd.CategoricalDtype):
            return np.asarray(col.cat.codes.to_numpy())
        return np.asarray(col.to_numpy())
    col = frame[name]
    if rows is not None:
        col = col.gather(rows)
    if str(col.dtype).startswith(("Categorical", "Enum")):
        col = col.to_physical()
    return np.asarray(col.to_numpy())


def _column_categories(frame, name):
    """The category labels of a categorical column (pandas / polars), else ``None``."""
    if isinstance(frame, pd.DataFrame):
        from ._fe_frame_ops import fe_column_dtype

        dt = fe_column_dtype(frame, name)
        return tuple(map(str, dt.categories)) if isinstance(dt, pd.CategoricalDtype) else None
    col = frame[name]
    if str(col.dtype).startswith(("Categorical", "Enum")):
        from mlframe._polars_categories import categorical_labels

        return tuple(categorical_labels(col))
    return None


def _dtype_names(dtypes) -> tuple:
    """``tuple(str(d) for d in dtypes)``, each distinct dtype named once: ``str`` of a numpy dtype runs Python code (about 10 us), and the signatures and the full hash of a 10000-column
    frame named 80000 dtypes a fit."""
    names: dict = {}
    out = []
    for d in dtypes:
        try:
            s = names.get(d)
            if s is None:
                s = names[d] = str(d)
        except TypeError:  # best-effort: an unhashable dtype object is named on its own
            s = str(d)
        out.append(s)
    return tuple(out)


def _named_frame_signature(arr, col_names) -> tuple:
    """Per-column strided sample of a pandas / polars frame: at most 1024 rows per column, no whole-frame conversion."""
    n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
    dtypes = _dtype_names(arr.dtypes)
    if n_rows == 0 or n_cols == 0:
        return ((n_rows, n_cols), dtypes, b"", col_names)
    _n_samples = 1024
    rows = np.asarray([int(i * (n_rows - 1) / (_n_samples - 1)) for i in range(_n_samples)] if n_rows >= _n_samples else list(range(n_rows)), dtype=np.int64)
    h = new_content_hasher()  # xxh3: blake2b read the 40 MB sample of a 10000-column frame at 0.4 GB/s
    block = _single_block_matrix(arr)
    if block is not None:
        # the column-major copy of the sampled rows is the concatenation of the per-column samples the loop below hashes one at a time: the same digest
        h.update(np.ascontiguousarray(block[rows].T).view(np.uint8).data)
        return ((n_rows, n_cols), dtypes, h.digest(), col_names)
    names = list(arr.columns)
    in_blocks = _block_row_samples(arr, rows) if getattr(arr.columns, "is_unique", False) else {}  # by position: a repeated name reads its own column path
    for c0 in range(0, len(names), _SIGNATURE_CHUNK_COLUMNS):
        chunk = names[c0 : c0 + _SIGNATURE_CHUNK_COLUMNS]
        sampled = {i: in_blocks[c0 + i] for i in range(len(chunk)) if c0 + i in in_blocks}
        if len(sampled) < len(chunk):
            missing = [i for i in range(len(chunk)) if i not in sampled]
            got = _matrix_column_samples(arr, [chunk[i] for i in missing], rows)
            sampled.update({missing[t]: v for t, v in got.items()})
        for i, name in enumerate(chunk):
            vals = sampled[i] if i in sampled else _column_values(arr, name, rows)
            if vals.dtype == object:
                h.update(repr(vals.tolist()).encode("utf-8"))
            else:
                h.update(np.ascontiguousarray(vals).view(np.uint8).data)
    return ((n_rows, n_cols), dtypes, h.digest(), col_names)


#: Columns of a frame whose sampled rows are gathered together (a 1024 x 512 block of the widest numeric dtype is 4 MB).
_SIGNATURE_CHUNK_COLUMNS = 512


def _matrix_column_samples(frame, names: list, rows: np.ndarray) -> dict:
    """``{position in names: column[rows]}`` for the columns of ``names`` that are views of a C-contiguous frame matrix (a frame built from a 2-D array), gathered a sampled row at a time across
    neighbouring columns: one strided column at a time touched a cache line per sampled row (0.9 s for the 10000 columns of a 100000 x 10000 frame). The values and dtype are those of
    ``_column_values(frame, name, rows)``; other columns are not in the result."""
    if not isinstance(frame, pd.DataFrame):
        return {}
    from ._fast_host_ops import _column_in_matrix, rows_of_columns_at

    by_dtype: dict = {}
    for i, name in enumerate(names):
        full = _column_values(frame, name)
        if type(full) is np.ndarray and full.ndim == 1 and full.dtype.kind in "fiub" and _column_in_matrix(full) is not None:
            by_dtype.setdefault(full.dtype, ([], []))
            by_dtype[full.dtype][0].append(i)
            by_dtype[full.dtype][1].append(full)
    out: dict = {}
    for dt, (positions, columns) in by_dtype.items():
        block = rows_of_columns_at(columns, rows, dt)
        for t, i in enumerate(positions):
            out[i] = block[t]
    return out


def _content_array_signature(arr) -> tuple:
    """Cheap content-based fingerprint of an array / DataFrame, O(columns) in cost and independent of the row count.

    Used as a cache key when ``id()`` is unreliable: the training suite copies X between model iterations, so semantically-equal X have distinct ``id(X)`` but
    identical content. Samples 1024 strided rows (per column for a frame, read column by column, never a whole-frame ``to_numpy()`` that would upcast every column
    into one dense block); column names (when available) are included so ``df`` vs ``df.rename(...)`` produce different keys (otherwise a fit on the renamed frame
    would replay the prior ``feature_names_in_`` and ``transform()`` would mis-select).

    Returns (shape, dtype_str, sampled_values_bytes, col_names); falls back to ``id(arr)`` on failure.
    """
    try:
        # Capture column names (DataFrames only) BEFORE unwrap so signature distinguishes df vs df.rename(...).
        col_names = None
        if hasattr(arr, "columns"):
            try:
                col_names = tuple(str(c) for c in arr.columns)
            except Exception as e:
                log_throttle(logger, "mrmr_fp.col_names", logging.WARNING, "MRMR content signature: reading column names failed (%s), the signature cannot tell a frame from its renamed copy", e)
                col_names = None
        if _is_named_frame(arr):
            return _named_frame_signature(arr, col_names)
        # Unwrap to numpy
        if hasattr(arr, "to_numpy"):
            try:
                np_arr = arr.to_numpy()
            except Exception as e:
                logger.debug("_content_array_signature: to_numpy() failed, falling back to id()-based key: %s", e)
                return ("uncached", uuid4().hex)
        elif hasattr(arr, "values"):
            np_arr = arr.values
        else:
            np_arr = arr
        if not hasattr(np_arr, "shape") or not hasattr(np_arr, "dtype"):
            return ("uncached", uuid4().hex)
        shape = np_arr.shape
        dtype_str = str(np_arr.dtype)
        # Strided 1024-position sample. The prior 10-cell sample collided on any two frames whose ten boundary cells happened to agree (e.g. column-wise outlier clip that preserves min/median/max rows). 1024 strided positions keep the fingerprint O(1) in n_rows yet make a content-collision astronomically unlikely while remaining cheaper than a full blake2b on 100GB frames.
        flat = np_arr.ravel()
        n = flat.size
        if n == 0:
            return (shape, dtype_str, b"", col_names)
        _n_samples = 1024
        idx = [int(i * (n - 1) / (_n_samples - 1)) for i in range(_n_samples)] if n >= _n_samples else list(range(n))
        try:
            sampled = bytes(flat[idx].tobytes())
        except Exception as e:
            logger.debug("_content_array_signature: strided sample failed, falling back to a unique never-matching key: %s", e)
            return ("uncached", uuid4().hex)
        return (shape, dtype_str, sampled, col_names)
    except Exception as e:
        logger.debug("_content_array_signature: content signature failed, falling back to a unique never-matching key: %s", e)
        return ("uncached", uuid4().hex)


def _target_to_numpy_values(y) -> np.ndarray:
    """Return a numpy view/array for sklearn-style targets.

    Pandas exposes both ``to_numpy`` and ``values``; Polars Series exposes ``to_numpy`` only. MRMR only needs
    the 1-D/2-D target vector for its temporary target columns, so normalize y directly without copying X.
    """
    if isinstance(y, np.ndarray):
        return y
    if hasattr(y, "to_numpy"):
        # Modern path: covers pandas Series/DataFrame and polars Series. Returned array is caller-safe (pandas returns a copy or read-only view; polars converts).
        return np.asarray(y.to_numpy())
    # ``.values`` fallback exists only for legacy duck-typed targets without ``to_numpy`` (custom wrappers around older sklearn arrays). Pandas/polars both flow
    # through the ``to_numpy`` branch above; the fallback can be dropped once legacy callers are gone.
    return np.asarray(y)


def _mrmr_y_corr_sample(y, max_sample: int = 1000) -> np.ndarray:
    """Deterministic strided numeric sample of a target for the identity-cache y-correlation gate.

    Returns a 1-D float array of length <= ``max_sample`` (never the full y; cheap on TB frames). Non-numeric
    targets are factorized to integer codes so a categorical y still yields a comparable numeric vector. The
    SAME stride rule is applied at write and read time so two samples align positionally for correlation.
    """
    arr = _target_to_numpy_values(y)
    arr = np.asarray(arr)
    if arr.ndim > 1:
        arr = arr.reshape(arr.shape[0], -1)[:, 0]
    n = arr.shape[0]
    if n == 0:
        return np.zeros(0, dtype=_crit_np_dtype())
    step = max(1, n // max_sample)
    sample = arr[::step][:max_sample]
    if not np.issubdtype(sample.dtype, np.number):
        # Factorize non-numeric (object/str/categorical) codes so the gate still has a numeric vector.
        _, codes = np.unique(sample.astype(str), return_inverse=True)
        return cast("np.ndarray", codes.astype(_crit_np_dtype()))
    return sample.astype(_crit_np_dtype())


def _mrmr_y_corr(a: np.ndarray, b: np.ndarray):
    """|Pearson correlation| between two equal-length numeric samples; ``None`` when undefined.

    Returns ``None`` (caller treats as "cannot confirm") when the lengths differ, either sample is constant, or
    the correlation is NaN. Used only by the identity-cache y-correlation gate, never on a hot per-row path.
    """
    if a is None or b is None:
        return None
    a = np.asarray(a, dtype=_crit_np_dtype())
    b = np.asarray(b, dtype=_crit_np_dtype())
    if a.shape[0] != b.shape[0] or a.shape[0] < 2:
        return None
    if not all_finite(a) or not all_finite(b):
        return None
    if a.std() == 0.0 or b.std() == 0.0:
        return None
    c = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(c):
        return None
    return c


def _target_name_signature(y) -> tuple:
    """Return a tuple of column names (or Series ``name``) for ``y`` if available.

    Two distinct targets with statistically-similar 10-cell samples (e.g. both balanced binary) must produce different cache keys; the target name (when the caller
    gave us a named Series / DataFrame) is the cheapest discriminator. Falls back to ``()`` when y is a bare ndarray.
    """
    try:
        if hasattr(y, "columns"):
            return tuple(str(c) for c in y.columns)
        name = getattr(y, "name", None)
        if name is not None:
            return (str(name),)
    except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
        logger.debug("suppressed: %s", e)
        pass
    return ()


# Single-entry "last computed" memo cache for MRMR's _full_x_content_hash. Caller sites at _mrmr_fit_impl.py:131 + :158 pass the SAME X frame in tight succession
# (line 131 builds the signature for the cache lookup; line 158 re-runs the full hash for the cache store key). The blake2b hash chain runs on the full X frame
# bytes - ~50ms on a 200MB frame per the fingerprint bench, but grows linear with frame size; on c0009-like wide post-FE frames the second call wastes seconds
# re-hashing the same bytes.
#
# Same safety model as _pipeline_cache._pre_pipeline_- cache_key memo: id() + shape discriminate against GC-recycled-id collisions, the two calls happen
# microseconds apart within MRMR.fit so the input is guaranteed unchanged.
_MRMR_LAST_X_HASH_CACHE: dict = {"id_shape": None, "hash": None, "ref": None}


def _x_hash_memo_hit(X: Any, key: tuple) -> "str | None":
    """The memoised digest when the single slot holds THIS object under ``key``, else ``None``. The key carries ``id(X)`` and a strided content sample, neither of which tells a recycled address from the same
    object (a freed frame's id reused by a same-shape frame that differs only outside the sampled cells), so the slot also holds a weak reference and a hit needs it to resolve to ``X`` itself. A frame that
    cannot be weakly referenced never hits."""
    with _MRMR_LAST_X_HASH_LOCK:
        if _MRMR_LAST_X_HASH_CACHE["id_shape"] != key:
            return None
        ref = _MRMR_LAST_X_HASH_CACHE.get("ref")
        if ref is None or ref() is not X:
            return None
        return str(_MRMR_LAST_X_HASH_CACHE["hash"])


def _x_hash_memo_store(X: Any, key: tuple, digest: str) -> None:
    """Publish ``digest`` for ``X`` under ``key`` (value, then the weak reference, then the key, under the slot's lock); a frame that cannot be weakly referenced leaves the slot empty."""
    import weakref

    try:
        ref = weakref.ref(X)
    except TypeError:
        ref = None
    with _MRMR_LAST_X_HASH_LOCK:
        _MRMR_LAST_X_HASH_CACHE["hash"] = digest
        _MRMR_LAST_X_HASH_CACHE["ref"] = ref
        _MRMR_LAST_X_HASH_CACHE["id_shape"] = key if ref is not None else None
# Guards BOTH the read and the write of the memo above. Dedicated rather than the identity-cache lock so a caller already holding that
# lock cannot deadlock here; re-entrant so a nested call on the same thread cannot either.
_MRMR_LAST_X_HASH_LOCK = _threading.RLock()


def _mrmr_identity_cache_key(estimator, X, y, sample_weight=None) -> str:
    """Key of ``estimator``'s entry in the cross-target identity cache: the X fingerprint, the optional y fingerprint, and the selector's params.

    ``MRMR.fit`` reads, stores and detects its own self-refit with this one key. Anything that seeds or probes the cache must build the key here
    as well: a key assembled from the X fingerprint alone matches no entry.
    """
    key = _mrmr_compute_x_fingerprint(X)
    if bool(getattr(estimator, "mrmr_identity_cache_include_y", False)):
        # Legitimately distinct targets on the same X get separate slots.
        key = key + "_yfp_" + _mrmr_compute_y_fingerprint_sample(y)
    if sample_weight is not None:
        # The weights change the relevance of every column, so an identity verdict reached under other weights (or none) must not license this fit to skip (AUD23-49).
        # Full content, not the strided sample used for y: a weight vector that differs only between sampled rows must still change the key (8 bytes a row, far below one fit).
        _w = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float64).reshape(-1))  # Intentional float64: fingerprint payload bytes of a cache key
        key = key + "_wfp_" + hashlib.blake2b(_w.view(np.uint8).data, digest_size=10).hexdigest()
    # Without the params, a permissive config that legitimately returned identity on this X licensed a stricter one (fewer features, different binning, other FE
    # flags) to skip its fit and "select" every column it never scored. The in-object signature and ``_FIT_CACHE`` layers already fold the same params signature.
    params = getattr(estimator, "_pre_fit_ctor_params_snapshot_", None)
    signature = _hashable_params_signature(params if params is not None else estimator.get_params(deep=True))
    return key + "_p_" + hashlib.blake2b(repr(signature).encode("utf-8"), digest_size=8).hexdigest()


def _full_x_content_hash(X, fresh: bool = False, signature: Any = None) -> str:
    """Full-content blake2b digest over X for collision-free cache keying.

    The cheap 1024-strided ``_content_array_signature`` is still used as a fast-path discriminator but two truly different X frames whose 1024 strided cells happen
    to coincide (e.g. after a column-wise outlier clip that preserves the sampled positions) collide. Folding a full blake2b of X.tobytes() into the ``_FIT_CACHE``
    key rules this out at O(len(X) bytes hashed) cost - negligible next to MRMR fit time (~50ms on a 200MB frame, vs minutes of actual screening).

    Mirrors ``_full_y_content_hash`` so the y-side and X-side guarantees are symmetric. Returns ``""`` on
    any conversion failure so the caller can choose to skip the cache rather than serve a wrong replay.

    A pandas / polars frame is hashed column by column (categoricals by their codes plus their category labels), never through one
    whole-frame ``to_numpy()``, which would upcast a mixed frame into a dense object block the size of the frame. A frame with a plain
    object column still returns ``""``: its values have no deterministic byte form.

    iter627 (perf): single-entry memo on (id(X), X.shape). MRMR.fit
    calls this twice with the same X (signature key + store key); the second call returns the cached hash without re-hashing.

    ``fresh=True`` ignores the memo (and refreshes it): the FIRST call of a fit passes it, because the memo key holds only the id and a 1024-row sample, so an in-place edit of an unsampled cell between two fits
    of the same frame object would otherwise return the old digest and replay the old ``support_`` (AUD23-01). Only the second call of the same fit may trust the memo.

    ``signature``: ``_content_array_signature(X)`` when the caller already computed it (the fit's cache key reads it too); the memo key then reuses it instead of sampling the frame again (0.56 s for a
    100000 x 10000 frame of mixed dtypes).
    """
    sh = getattr(X, "shape", None)
    try:
        if _is_named_frame(X):
            return _full_named_frame_hash(X, sh, fresh, signature)
        if hasattr(X, "to_numpy"):
            try:
                arr = X.to_numpy()
            except Exception as e:
                log_throttle(logger, "_mrmr_fingerprints._full_x_content_hash", logging.WARNING, "_full_x_content_hash: to_numpy() failed, skipping the full-content cache disambiguator: %s", e)
                return ""
        elif hasattr(X, "values"):
            arr = X.values
        else:
            arr = X
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        # Object dtype (mixed-type pandas frames) cannot be hashed via tobytes deterministically; skip cache.
        if arr.dtype == object:
            return ""
        # Fast-path memo: a recycled id(X) across fits (freed frame A, new frame B allocated at the same address + same shape) made the old (id, shape)-only key return
        # A's digest for B. Fold the cheap 10-cell strided content signature into the key so a different B is a memo MISS (recompute), while the intra-fit second call on
        # the SAME X (id+shape+content all identical) still hits and skips the full hash.
        id_shape = (id(X), sh if sh is not None else (None,), _content_array_signature(arr))
        # Compare the key and fetch the value under one lock. As two unlocked reads, a concurrent writer could publish another frame's
        # digest between them, and this would return that digest for this frame whichever field the writer set first.
        hit = None if fresh else _x_hash_memo_hit(X, id_shape)
        if hit is not None:
            return hit
        # blake2b reads the contiguous array via the buffer protocol directly (no .tobytes() copy); bit-identical to hashing tobytes() bytes.
        from mlframe._array_buffer import array_buffer
        h = new_content_hasher()
        h.update(array_buffer(arr))
        h.update(str(arr.shape).encode())
        h.update(str(arr.dtype).encode())
        # Fold column names (DataFrame-only) so df vs df.rename produce different keys.
        if hasattr(X, "columns"):
            try:
                h.update(",".join(str(c) for c in X.columns).encode())
            except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
                logger.debug("suppressed: %s", e)
                pass
        result = str(h.hexdigest())
        # Same lock as the read above, so a reader never observes a half-written (key, value) pair.
        _x_hash_memo_store(X, id_shape, result)
        return result
    except Exception as e:
        log_throttle(logger, "_mrmr_fingerprints._full_x_content_hash", logging.WARNING, "_full_x_content_hash: full-content hash failed, skipping the full-content cache disambiguator: %s", e)
        return ""


def _full_named_frame_hash(X, sh, fresh: bool = False, signature: Any = None) -> str:
    """``_full_x_content_hash`` for a pandas / polars frame: one blake2b updated column by column, behind the same single-slot memo."""
    columns = list(X.columns)
    # The memo key needs only the cheap strided signature, so a hit returns before any column is extracted and copied (the extraction was paid on every call,
    # hit or miss).
    id_shape = (id(X), sh if sh is not None else (None,), _content_array_signature(X) if signature is None else signature)
    hit = None if fresh else _x_hash_memo_hit(X, id_shape)
    if hit is not None:
        return hit
    views = []
    block = _single_block_matrix(X)
    if block is not None:  # one numeric dtype: the columns are views of the frame's matrix (no categoricals, no objects), read without a pandas lookup per column
        views = [(name, block[:, j], None) for j, name in enumerate(columns)]
    for name in columns if block is None else ():
        vals = _column_values(X, name)
        if vals.dtype == object:
            return ""
        views.append((name, vals, _column_categories(X, name)))
    h = new_content_hasher()
    # the columns are hashed in the frame's order, each column's digest after another, so the digest does not depend on the layout (a frame over one row-major matrix and its copy with separate
    # columns get the same key); a run of float columns of one dtype and length is copied by the tiled transpose into a block a chunk at a time (a strided column of a frame matrix costs a cache line
    # an element, 7 ms for 500000 rows, and the copy of every column held together was 2 GB)
    _hash_column_views(h, views, block)
    h.update(str(_dtype_names(X.dtypes)).encode())
    h.update(",".join(str(c) for c in columns).encode())
    result = str(h.hexdigest())
    _x_hash_memo_store(X, id_shape, result)
    return result


def _hash_column_views(h, views: list, matrix: Any = None) -> None:
    """Fold the ``(name, values, categories)`` columns into ``h`` in order: each column's 128-bit digest, then its name, dtype code and shape (and its categories).

    A float32 / double-precision column's digest is its four lanes from the shared column scan (``_frame_column_scan``), which do not depend on how the column is laid out: the columns that
    are views of one frame matrix come from one pass over it, recorded for the fit (the degenerate audit and the fit-entry inf check read the same pass, so the hash usually finds it
    made), the others are scanned one by one on :data:`_HASH_WORKERS` threads. Any other column's digest is the xxh3 digest of its bytes (:func:`_column_digests`) on the same threads.
    At 100000 x 10000 float32 the byte digests through the tiled transposes (:func:`_hash_column_views_bytes`, not the default) took 1.19 s; the scan takes 0.2 s."""
    from concurrent.futures import ThreadPoolExecutor

    from ._frame_column_scan import matrix_scan_digests

    digests, singles = matrix_scan_digests(views, matrix)  # ``matrix``: the frame's one block whose column i is views[i]
    alone = set(singles)
    others = [i for i, d in enumerate(digests) if d is None and i not in alone]
    with ThreadPoolExecutor(max_workers=_HASH_WORKERS, thread_name_prefix="mlframe-hash") as pool:
        if singles:
            for i, d in zip(singles, pool.map(_scan_digest, [views[i][1] for i in singles])):
                digests[i] = d
        if others:
            arrs = [views[i][1] for i in others]
            if len(arrs) < 2 * _HASH_WORKERS:
                got = _column_digests(arrs)
            else:
                size = -(-len(arrs) // _HASH_WORKERS)
                got = [d for part in pool.map(_column_digests, [arrs[s : s + size] for s in range(0, len(arrs), size)]) for d in part]
            for i, d in zip(others, got):
                digests[i] = d
    for (name, vals, categories), d in zip(views, digests):
        h.update(d)
        h.update(f"|{name}|{vals.dtype.str}|{vals.shape}".encode())  # dtype.str ('<f4'): str(dtype) cost 14 us a column
        if categories is not None:
            h.update(repr(categories).encode("utf-8"))


def _scan_digest(values: np.ndarray) -> bytes:
    """The scan digest of one float32 / double-precision column read on its own (the byte digest for another dtype)."""
    from ._frame_column_scan import column_scan_digest

    got = column_scan_digest(values)
    return _column_digests([values])[0] if got is None else got


def _hash_column_views_bytes(h, views: list) -> None:
    """Fold the ``(name, values, categories)`` columns into ``h`` one by one, a chunk of 64 at a time (a run of strided float columns copied by the tiled transpose). Not the default: every
    column's digest is the xxh3 digest of its bytes (:func:`_hash_column_views` takes a float column's from the shared column scan).

    Each column goes in as the 128-bit digest of its bytes (:func:`_column_digests`), the digests of a chunk made on :data:`_HASH_WORKERS` threads (xxh3 releases the GIL; one thread read
    8.8 GB/s, four 15 GB/s: 0.75 s of a 100000 x 10000 fit), then its name, dtype code and shape, in the frame's order. Two chunk buffers take turns: a worker thread transposes the next chunk
    while the current one is hashed, and reusing the buffers spares the first-touch page faults a fresh chunk paid.

    Rejected: the two hash lanes of the degenerate audit's fused block scan per column, read in place on the edge pool (0.65 s against 0.29 s here for a 100000 x 3000 block,
    0.20 s against 0.08 s for 1000 separate columns): the scalar 64-bit multiply rounds are slower than the transpose plus xxh3."""
    step = 64
    chunks = [views[c0 : c0 + step] for c0 in range(0, len(views), step)]
    plan = [_strided_float_run(part) for part in chunks]
    bufs: list = [None, None]

    def _block(i: int) -> "np.ndarray | None":
        """The chunk ``i`` as the rows of buffer ``i % 2``, or ``None`` when its columns are hashed as they are."""
        if not plan[i]:
            return None
        from ._fast_host_ops import rows_of_columns

        first = chunks[i][0][1]
        b = bufs[i % 2]
        if b is None or b.dtype != first.dtype or b.shape[1] != first.shape[0]:
            b = bufs[i % 2] = np.empty((step, first.shape[0]), dtype=first.dtype)
        return rows_of_columns([v for _n, v, _c in chunks[i]], out=b[: len(chunks[i])])

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=_HASH_WORKERS, thread_name_prefix="mlframe-hash") as pool:
        if sum(plan) < 2:
            for i, part in enumerate(chunks):
                _hash_chunk(h, part, _block(i), pool)
            return
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlframe-hash-transpose") as ex:
            nxt = ex.submit(_block, 0)
            for i, part in enumerate(chunks):
                block = nxt.result()
                if i + 1 < len(chunks):
                    nxt = ex.submit(_block, i + 1)  # fills the other buffer: ``block`` is not overwritten before it is hashed
                _hash_chunk(h, part, block, pool)


#: Threads that hash the columns of a chunk (the hash is memory-bound: 2 threads 0.071, 4 0.065, 8 0.061 s for 1 GB of columns against 0.113 s on one).
_HASH_WORKERS = 4


def _strided_float_run(part: list) -> bool:
    """Whether the chunk ``part`` of ``(name, values, categories)`` is a run of at least 16 float columns of one dtype and length, not all contiguous (worth one tiled transpose)."""
    first = part[0][1]
    same = len(part) >= 16 and all(isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype == first.dtype and v.shape == first.shape and v.dtype.kind == "f" for _n, v, _c in part)
    return same and not all(v.flags.c_contiguous for _n, v, _c in part)


def _column_digests(arrs: list) -> "list[bytes]":
    """The 128-bit content digest of each array's contiguous bytes."""
    from mlframe._array_buffer import array_buffer

    out = []
    for a in arrs:
        hh = new_content_hasher()
        hh.update(array_buffer(a))
        out.append(hh.digest())
    return out


def _hash_chunk(h, part: list, block: "np.ndarray | None", pool: Any = None) -> None:
    """Fold the columns of ``part`` into ``h`` (column ``i`` read from ``block[i]`` when the chunk was transposed): each column's digest, its name, dtype code and shape, and its categories.
    ``pool``: the executor the digests are split over (a slice of the chunk a thread)."""
    arrs = [block[i] if block is not None else vals for i, (_n, vals, _c) in enumerate(part)]
    if pool is None or len(arrs) < 2 * _HASH_WORKERS:
        digests = _column_digests(arrs)
    else:
        size = -(-len(arrs) // _HASH_WORKERS)
        digests = [d for got in pool.map(_column_digests, [arrs[s : s + size] for s in range(0, len(arrs), size)]) for d in got]
    for (name, _vals, categories), a, d in zip(part, arrs, digests):
        h.update(d)
        h.update(f"|{name}|{a.dtype.str}|{a.shape}".encode())  # dtype.str ('<f4'): str(dtype) cost 14 us a column
        if categories is not None:
            h.update(repr(categories).encode("utf-8"))


def _full_y_content_hash(y) -> str:
    """Return a hex digest covering the full content of ``y`` for cache-key disambiguation.

    The 10-sample ``_content_array_signature`` collides on targets whose sampled cells coincide (common for balanced binary classification). A full blake2b over
    y.tobytes() rules this out; the cost is O(len(y)) bytes hashed, which is negligible next to the actual MRMR fit. Returns ``""`` on any conversion failure so the
    caller can choose to skip the cache.
    """
    try:
        arr = _target_to_numpy_values(y)
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        # ascontiguousarray covers non-contiguous slices; blake2b then reads its buffer directly (no .tobytes() copy), bit-identical to hashing the bytes.
        h = hashlib.blake2b(np.ascontiguousarray(arr), digest_size=16)  # type: ignore[arg-type]  # ndarray supports the buffer protocol; hashlib's Buffer stub doesn't recognize it
        # Fold shape + dtype so reshape-only changes also bust the key.
        h.update(str(arr.shape).encode())
        h.update(str(arr.dtype).encode())
        return h.hexdigest()
    except Exception as e:
        log_throttle(logger, "_mrmr_fingerprints._full_y_content_hash", logging.WARNING, "_full_y_content_hash: full-content hash failed, skipping the full-content cache disambiguator: %s", e)
        return ""


# Constructor-parameter names of ``MRMR``. Resolved from the live class on first replay rather than at import time because importing ``MRMR`` here would
# close the ``_mrmr_class -> _mrmr_fingerprints`` import cycle; the one-time computation is guarded by ``_MRMR_IDENTITY_FP_LOCK`` so concurrent first
# replays (joblib threads) cannot race the module-global write.
_MRMR_INIT_PARAM_NAMES: frozenset[str] | None = None


def _replay_fitted_state(target: MRMR, source: MRMR) -> int:
    """Copy fitted attributes from ``source`` onto ``target``, preserving target's constructor params intact.

    A cloned MRMR has its own constructor params + ``signature=None`` + no fitted state; we want to inherit ``support_``, ``_engineered_recipes_``,
    ``_cat_fe_cache_``, ``ranking_``, etc. WITHOUT overwriting any constructor params. Returns the number of attributes replayed.
    """
    global _MRMR_INIT_PARAM_NAMES
    if _MRMR_INIT_PARAM_NAMES is None:
        with _MRMR_IDENTITY_FP_LOCK:
            if _MRMR_INIT_PARAM_NAMES is None:
                import inspect
                # Use target.__class__ instead of the (TYPE_CHECKING-only) ``MRMR`` symbol; both source and target are MRMR instances at runtime.
                _MRMR_INIT_PARAM_NAMES = frozenset(p for p in inspect.signature(target.__class__.__init__).parameters if p != "self")
    # ``MRMR._FIT_CACHE[key]`` stores the LIVE first-fitted instance, so the cached source's fitted attributes are the canonical copy every future
    # replay reads. Any mutable fitted attribute that is merely shallow-assigned onto a replayed target is then SHARED with the cache entry, so an
    # in-place mutation by any caller of the replayed instance silently corrupts the source and all later replays. The safe contract: deep-copy
    # everything that is not an immutable scalar (bool/int/float/complex), str/bytes/bytearray-of-immutable, None, or a frozenset; keep a fast-path
    # only for ndarrays, where the dense state can be large and the read-only freeze prevents accidental cache corruption without a full copy.
    import copy as _deepcopy_mod
    # Small public learned-index arrays a downstream caller may legitimately mutate in place. They are tiny (O(n_selected)), so a writeable per-replay
    # copy is cheap AND makes a cache-replayed instance behave IDENTICALLY to a cold-fit one (D7: cold fit's ``support_`` is writeable, so the replay's
    # must be too). Larger internal ndarrays keep the read-only freeze-and-share fast-path for density.
    _WRITEABLE_PUBLIC_INDEX_ARRAYS = ("support_", "ranking_")
    _IMMUTABLE_SCALAR_TYPES = (bool, int, float, complex, str, bytes, type(None), frozenset)
    # Per-instance transient runtime state that must NEVER be copied from ``source`` onto ``target``:
    # each instance's OWN lazily-created re-entrancy lock guards ITS OWN concurrent-fit() detection. Replaying the cached source's lock object here would alias the
    # target's ``fit()`` wrapper (which already acquired the target's own, different, lock) to release a lock it never acquired - "release unlocked lock" RuntimeError
    # on every cache-hit replay.
    _TRANSIENT_INSTANCE_KEYS = frozenset({"_fit_reentrancy_lock_", "_pre_fit_ctor_params_snapshot_"})
    # the raw rejection records, and the same list kept for the ledger frame's first read (``PENDING_LEDGER_KEY``)
    _LEDGER_RECORD_KEYS = frozenset({"_fe_rejection_records_", "_fe_rejection_ledger_src_"})
    n_replayed = 0
    ledger_copies: dict = {}  # id of a ledger record list -> its copy (the source keeps alive every list it names)
    for k, v in source.__dict__.items():
        if k in _MRMR_INIT_PARAM_NAMES or k in _TRANSIENT_INSTANCE_KEYS:
            continue
        if isinstance(v, np.ndarray):
            if k in _WRITEABLE_PUBLIC_INDEX_ARRAYS:
                # Hand the target its OWN writeable copy so cold-fit and replayed instances behave identically on public index arrays.
                target.__dict__[k] = v.copy()
            else:
                # Freeze the source ndarray so any in-place write raises instead of silently corrupting the shared cache entry; only freeze arrays
                # we own (skip views/slices) and share the (now read-only) buffer with the target for density.
                if v.flags.owndata and v.flags.writeable:
                    try:
                        v.flags.writeable = False
                    except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
                        logger.debug("suppressed: %s", e)
                        pass
                target.__dict__[k] = v
        elif isinstance(v, _IMMUTABLE_SCALAR_TYPES):
            target.__dict__[k] = v
        else:
            # Everything else (dict / list / set, pandas DataFrame/Series, dataclasses like CatFEState, friend_graph_, dict-of-arrays replay state,
            # any other object carrying mutable state) is deep-copied so a mutation on the replayed instance never reaches back to the cached source.
            try:
                # the immutable pair records shared, the rest deep-copied; one list under both keys stays one list
                if k in _LEDGER_RECORD_KEYS and type(v) is list:
                    from ._fe_rejection_ledger import copy_ledger_records

                    replayed = ledger_copies.get(id(v))
                    if replayed is None:
                        replayed = ledger_copies[id(v)] = copy_ledger_records(v)
                else:
                    replayed = _deepcopy_mod.deepcopy(v)
            except Exception as e:
                # A non-deepcopyable fitted artefact (e.g. a live framework handle) falls back to the legacy shared assignment rather than failing
                # the whole replay; such objects are rare and treated as read-only by callers.
                log_throttle(logger, "mrmr_fp.replay_deepcopy", logging.WARNING, "MRMR replay: deepcopy of fitted attribute %r failed (%s), the replayed instance shares it with the cached source", k, e)
                replayed = v
            target.__dict__[k] = replayed
        n_replayed += 1
    return n_replayed


def _lazy_chunks(iterable, chunk_size: int):
    """Lazily yield successive ``chunk_size``-sized lists from ``iterable``.

    Peak memory is O(chunk_size), not O(len(iterable)). Used by ``_run_fe_step`` to avoid materialising all O(k^2) feature pairs at once on wide datasets (k=5000
    features = 12.5M pairs, ~300 MB tuple-list before chunking).
    """
    if chunk_size < 1:
        raise ValueError(f"_lazy_chunks: chunk_size must be >= 1, got {chunk_size}")
    it = iter(iterable)
    while True:
        chunk = list(islice(it, chunk_size))
        if not chunk:
            break
        yield chunk
