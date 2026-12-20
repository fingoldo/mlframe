"""Dataset-level discretisation entry points.

`categorize_dataset` is the top-level entry called by ``MRMR.fit`` (pandas / polars, NaN-aware, optional adaptive per-feature binning). It leans on the
numeric-column kernels and missing-value handling in the parent module ``discretization``; those are lazy-imported in-body to avoid an import cycle.
`create_redundant_continuous_factor` is a test / benchmark synthetic-data helper.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, Set, cast

import numpy as np
from mlframe.feature_selection.filters._fast_host_ops import take_columns
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

from mlframe._numba_parallel_guard import parallel_kernel_entry
import pandas as pd

from mlframe.utils.log_throttle import log_throttle
from mlframe.utils.env_flags import env_int

if TYPE_CHECKING:
    import polars as pl

    from .._binning_spec import BinningSpec

logger = logging.getLogger(__name__)

_xxh3_128: Optional[Callable] = None
try:
    import xxhash as _xxhash

    _xxh3_128 = _xxhash.xxh3_128_digest
except Exception as e:  # nosec B110 - xxhash optional: falls back to blake2b below
    logger.debug("xxhash unavailable, falling back to blake2b for content hashing: %s", e)


def _discretize_input_dtype():
    """Working dtype for the numeric matrix that ``categorize_dataset`` discretises.

    ``categorize_dataset`` copies ALL numeric columns into one dense array before binning (``arr = df[...].to_numpy(...)``) - a second full-frame copy that coexists
    with the caller's (already large) engineered float frame, and is the dominant term of the large-n FE peak (a 1M-row fit projects to ~21GB, OOMing a 16GB box).
    Quantile / MDLP edges + searchsorted do NOT need
    double: float32 edges differ only at ~1e-7 (far below the selection-altering ~1e-3 bar) and only
    for values sitting exactly on a bin edge.

    DEFAULT ON as of 2026-07-09 (the ~21GB->~10GB memory cut; corrective mechanisms default ON once validated - see
    ``tests/feature_selection/MRMR_FE_PERF_NOTES.md`` 2026-06-17 entry, which measured selection IDENTICAL float32-vs-double on the canonical 60k fit). Set
    ``MLFRAME_DISCRETIZE_FLOAT32=0`` to force the legacy double path (e.g. bit-exact replay of a pre-2026-07-09 fit).
    """
    if os.environ.get("MLFRAME_DISCRETIZE_FLOAT32", "").strip() in ("0", "false", "False"):
        # Intentional float64: the legacy discretization path, selected by MLFRAME_DISCRETIZE_FLOAT32=0 for bit-exact replay
        return np.float64
    return np.float32


# ---------------------------------------------------------------------------
# Cross-instance per-column code cache for the UNSUPERVISED numeric path.
# ---------------------------------------------------------------------------
# Unsupervised fixed-count binning (``binning=None`` or ``nbins_rule='fixed'`` -> ``discretize_2d_array``) bins each numeric column INDEPENDENTLY of every other
# column AND of the target, so a column's ordinal codes are a pure function of (its values, n_bins, method, min_ncats, dtype). Across a suite that trains MANY
# targets on the SAME feature frame, every feature column recurs byte-identically while only the (injected) target column is new, so caching per-column codes lets
# the 2nd..Nth target reuse the feature codes and rebin only the target. The cache is process-wide + LRU-bounded; keyed on a content hash so a hit is
# bit-identical BY CONSTRUCTION.
# NOTE: deliberately NOT used on the supervised ``binning`` path (mdlp/optimal_joint/...), where bins
# depend on y -> a feature's codes differ per target and sharing would be WRONG. Disable via env if needed.
from collections import OrderedDict as _OrderedDict
from mlframe._array_buffer import array_buffer
from mlframe.feature_selection.filters._fe_family_timing import fe_family_timer, fe_timed
from mlframe.feature_selection.filters._fe_frame_device_store import forget_rows_mirror, register_matrix

_NUMERIC_CODE_CACHE: "_OrderedDict[bytes, np.ndarray]" = _OrderedDict()
# Total bytes of cached column-code arrays to retain (column codes are n_rows*dtype; gate so a 100GB-frame
# fit cannot pin unbounded RAM). Override via env. Default 512 MB.
_NUMERIC_CODE_CACHE_MAX_BYTES = env_int("MLFRAME_DISCRETIZE_COL_CACHE_MAX_BYTES", 512 * 1024 * 1024, minimum=0)
_NUMERIC_CODE_CACHE_BYTES = 0
# categorize_dataset runs under joblib backend="threading"; guard every mutation of the OrderedDict AND the byte counter so concurrent workers cannot corrupt the
# dict (RuntimeError on concurrent mutation) or drift the accounting. The expensive discretize kernel + blake2b hashing stay OUTSIDE the lock -> still parallel.
_NUMERIC_CODE_CACHE_LOCK = threading.Lock()

# The whole code matrix of the unsupervised numeric path, keyed by the digests of all its columns: a repeat call on the same frame (another target, another fit) returns one contiguous copy instead of
# assembling the matrix column by column (100 strided column writes cost about 0.12 s at 100000 x 100; the hashes themselves cost 4 ms). One matrix is kept at a time up to the byte budget
# (``MLFRAME_DISCRETIZE_MATRIX_CACHE_MAX_BYTES``, default 256 MB, 0 disables); a matrix over the budget is simply not cached.
_NUMERIC_MATRIX_CACHE: "_OrderedDict[bytes, np.ndarray]" = _OrderedDict()
_NUMERIC_MATRIX_CACHE_MAX_BYTES = env_int("MLFRAME_DISCRETIZE_MATRIX_CACHE_MAX_BYTES", 256 * 1024 * 1024, minimum=0)
_NUMERIC_MATRIX_CACHE_BYTES = 0


def _log_numeric_code_cache_occupancy() -> None:
    """Emit a DEBUG-level snapshot of the process-wide numeric-code cache's current occupancy (entry count + bytes vs its cap), so cache growth/eviction is visible when needed without polling the module globals directly."""
    logger.debug(
        "categorize_dataset: numeric-code cache occupancy: %d entries, %d bytes (cap %d bytes).",
        len(_NUMERIC_CODE_CACHE), _NUMERIC_CODE_CACHE_BYTES, _NUMERIC_CODE_CACHE_MAX_BYTES,
    )


def clear_numeric_code_cache() -> int:
    """Drop the process-wide unsupervised-discretization code caches (per column and whole matrix); returns the per-column entry count cleared."""
    global _NUMERIC_CODE_CACHE_BYTES, _NUMERIC_MATRIX_CACHE_BYTES
    with _NUMERIC_CODE_CACHE_LOCK:
        n = len(_NUMERIC_CODE_CACHE)
        _NUMERIC_CODE_CACHE.clear()
        _NUMERIC_CODE_CACHE_BYTES = 0
        _NUMERIC_MATRIX_CACHE.clear()
        _NUMERIC_MATRIX_CACHE_BYTES = 0
    return n


def _discretize_2d_array_col_cached(arr, *, n_bins, method, min_ncats, dtype, discretize_2d_array):
    """Per-column cached wrapper over ``discretize_2d_array`` for the unsupervised numeric path.

    Bit-identical to ``discretize_2d_array(arr, ...)`` (each column is rebuilt by the SAME kernel on the SAME values; only previously-seen columns are served from
    cache). Columns not yet cached are computed in ONE batched ``discretize_2d_array`` call over the uncached sub-matrix, then memoised. Gated off when the cache is
    disabled, the matrix is empty, or a single column's codes would exceed the byte budget.
    """
    global _NUMERIC_CODE_CACHE_BYTES
    if os.environ.get("MLFRAME_DISCRETIZE_COL_CACHE", "1").strip() in ("0", "false", "False"):
        return discretize_2d_array(arr=arr, n_bins=n_bins, method=method, min_ncats=min_ncats, min_values=None, max_values=None, dtype=dtype)
    n_rows, n_cols = (arr.shape[0], arr.shape[1]) if arr.ndim == 2 else (arr.shape[0] if arr.ndim else 0, 0)
    if n_cols == 0 or n_rows == 0:
        return discretize_2d_array(arr=arr, n_bins=n_bins, method=method, min_ncats=min_ncats, min_values=None, max_values=None, dtype=dtype)

    _param_tag = repr((int(n_bins), str(method), int(min_ncats), np.dtype(dtype).str)).encode()
    # Hash every column FIRST, outside the lock (the hashing is the costly part and needs no shared state), so concurrent threads hash in parallel. ONE bulk transpose
    # instead of ``n_cols`` separate ``np.ascontiguousarray(arr[:, j])`` copies: each column-slice of the C-order ``arr`` is non-contiguous (strided), so copying them
    # one at a time (the previous code) pays that strided-gather cost ``n_cols`` times; ``arr.T`` made contiguous ONCE gives each column as a contiguous ROW
    # (``arrT[j]``), no further copy needed. Bit-identical bytes either way.
    arrT = np.ascontiguousarray(arr.T)
    keys: list = []
    if _xxh3_128 is not None:
        # xxh3 (non-cryptographic, content-only fingerprint - this cache key never needs collision resistance against an adversary) is an order of magnitude faster than
        # blake2b for this purpose; 128-bit digest keeps the same collision margin blake2b's digest_size=16 gave.
        keys.extend(_xxh3_128(arrT[j]) + _param_tag for j in range(n_cols))
    else:
        for j in range(n_cols):
            hh = hashlib.blake2b(array_buffer(arrT[j]), digest_size=16)
            hh.update(_param_tag)
            keys.append(hh.digest())

    matrix_key = hashlib.blake2b(b"".join(keys) + _param_tag, digest_size=16).digest()
    with _NUMERIC_CODE_CACHE_LOCK:
        whole = _NUMERIC_MATRIX_CACHE.get(matrix_key)
        if whole is not None and whole.shape == (n_rows, n_cols):
            _NUMERIC_MATRIX_CACHE.move_to_end(matrix_key)
            return whole.copy()

    out = np.empty((n_rows, n_cols), dtype=dtype)
    uncached_cols: list = []
    with _NUMERIC_CODE_CACHE_LOCK:
        for j in range(n_cols):
            hit = _NUMERIC_CODE_CACHE.get(keys[j])
            if hit is not None and hit.shape[0] == n_rows:
                out[:, j] = hit
                _NUMERIC_CODE_CACHE.move_to_end(keys[j])
            else:
                uncached_cols.append(j)

    if uncached_cols:
        # Compute the uncached columns OUTSIDE the lock (the whole point of the threading backend).
        sub = arr if len(uncached_cols) == n_cols else arrT[uncached_cols].T if arr.flags.f_contiguous and not arr.flags.c_contiguous else take_columns(arr, uncached_cols)  # the whole frame, or its columns as rows, is not copied again
        sub_codes = discretize_2d_array(arr=sub, n_bins=n_bins, method=method, min_ncats=min_ncats, min_values=None, max_values=None, dtype=dtype)
        _per_col_bytes = n_rows * np.dtype(dtype).itemsize
        # the codes' columns become contiguous rows by ONE tiled transpose (a strided gather per column cost a cache line per element: 0.75 s of 2.6 s at 200000 x 300), and a frame with no cached column
        # IS the codes matrix (no second (n, k) buffer and fill)
        from .._fast_host_ops import _tiled_transpose_inner

        subT = np.empty((len(uncached_cols), n_rows), dtype=sub_codes.dtype)
        _tiled_transpose_inner(np.ascontiguousarray(sub_codes), np.arange(len(uncached_cols), dtype=np.int64), subT)
        if len(uncached_cols) == n_cols:
            out = sub_codes
        with _NUMERIC_CODE_CACHE_LOCK:
            for _i, j in enumerate(uncached_cols):
                col_codes = subT[_i].copy()
                if out is not sub_codes:
                    out[:, j] = col_codes
                # ``keys[j] not in cache`` guards the byte counter against a concurrent thread that recomputed the SAME column meanwhile (the stored array is bit-identical either
                # way, but double-adding its bytes would drift the accounting and over-evict).
                if _per_col_bytes <= _NUMERIC_CODE_CACHE_MAX_BYTES and keys[j] not in _NUMERIC_CODE_CACHE:
                    _NUMERIC_CODE_CACHE[keys[j]] = col_codes
                    _NUMERIC_CODE_CACHE_BYTES += _per_col_bytes
                    while _NUMERIC_CODE_CACHE_BYTES > _NUMERIC_CODE_CACHE_MAX_BYTES and len(_NUMERIC_CODE_CACHE) > 1:
                        _ek, _ev = _NUMERIC_CODE_CACHE.popitem(last=False)
                        _NUMERIC_CODE_CACHE_BYTES -= _ev.shape[0] * _ev.dtype.itemsize
    _store_matrix(matrix_key, out)
    return out


def _store_matrix(matrix_key: bytes, out: np.ndarray) -> None:
    """Keep ``out`` (a copy) as the cached whole matrix of ``matrix_key`` when it fits the byte budget; older matrices go first."""
    global _NUMERIC_MATRIX_CACHE_BYTES
    if out.nbytes > _NUMERIC_MATRIX_CACHE_MAX_BYTES:
        return
    kept = out.copy()
    with _NUMERIC_CODE_CACHE_LOCK:
        if matrix_key in _NUMERIC_MATRIX_CACHE:
            return
        _NUMERIC_MATRIX_CACHE[matrix_key] = kept
        _NUMERIC_MATRIX_CACHE_BYTES += kept.nbytes
        while _NUMERIC_MATRIX_CACHE_BYTES > _NUMERIC_MATRIX_CACHE_MAX_BYTES and len(_NUMERIC_MATRIX_CACHE) > 1:
            _, evicted = _NUMERIC_MATRIX_CACHE.popitem(last=False)  # evict-ok: a miss rebuilds the matrix from the per-column cache
            _NUMERIC_MATRIX_CACHE_BYTES -= evicted.nbytes


def create_redundant_continuous_factor(
    df: pd.DataFrame,
    factors: Sequence[str],
    agg_func: Callable = np.sum,
    noise_percent: float = 5.0,
    dist: Optional[Any] = None,
    dist_args: tuple = (),
    name: str | None = None,
    sep: str = "_",
    random_state: int | np.random.RandomState | None = None,
) -> None:
    """Out of a few continuous factors, craft a new factor with known relationship and amount of redundancy. Used by tests / benchmark harnesses, not by ``MRMR`` directly.

    ``random_state`` seeds the fallback uniform noise (and is passed to ``dist.rvs`` when ``dist`` supports it) so the crafted factor is reproducible without disturbing
    numpy's process-global RNG.
    """
    from sklearn.utils import check_random_state

    rng = check_random_state(random_state)
    if dist:
        rvs = dist.rvs
        # Assert -> AttributeError.
        if not callable(rvs):
            raise AttributeError(f"dist must have a callable .rvs method; got {dist!r}.")
        noise = rvs(*dist_args, size=len(df), random_state=rng)
    else:
        noise = rng.random(len(df))

    val_min, val_max = noise.min(), noise.max()
    if np.isclose(val_max, val_min):
        noise = np.zeros(len(noise), dtype=np.float32)
    else:
        noise = (noise - val_min) / (val_max - val_min)

    if not name:
        name = sep.join(factors) + sep + f"{noise_percent:.0f}%{dist.name if dist else ''}noise"

    df[name] = agg_func(df[factors].values, axis=1) * (1 + (noise - 0.5) * noise_percent / 100)


def numeric_column_names(df: Any) -> Set[str]:
    """Names ``categorize_dataset`` will DISCRETISE (numeric) rather than encode as raw level codes (categorical).

    Exposed because the bin count of a discretised numeric column means something completely different from the bin count of a categorical one: under a supervised
    strategy (MDLP) it grows with how well the column explains the target, so a "too many bins" cardinality guard applied to it drops the STRONGEST feature rather
    than a user_id-style nuisance column. Callers that gate on cardinality have to tell the two apart.
    """
    try:
        import polars as _pl

        if isinstance(df, _pl.DataFrame):
            return {name for name, dt in df.schema.items() if not _is_polars_categorical_dtype(dt)}
    except ImportError:
        pass
    return set(df.head(5).select_dtypes(exclude=("category", "object", "string", "bool")).columns.values.tolist())


def _is_polars_categorical_dtype(dt) -> bool:
    """True if a polars dtype should be treated as categorical (string/categorical/boolean/enum) rather than numeric for discretization purposes."""
    import polars as pl

    return dt == pl.Utf8 or dt == pl.String or dt == pl.Categorical or dt == pl.Boolean or (hasattr(pl, "Enum") and isinstance(dt, pl.Enum))


def _assign_nan_bin_codes(
    data: np.ndarray, _nan_mask: np.ndarray, per_col_bins: Optional[list], n_bins: int, arr: np.ndarray,
) -> None:
    """Overwrite the NaN positions of ``data`` in place with each column's dedicated NaN bin code (one past the column's highest regular code)."""
    # per-COLUMN NaN bin code. Pre-fix used the constructor ``n_bins`` as the dedicated NaN code for every column, but the per-column-edges ``binning`` branch
    # produces per-column bin counts that often exceed ``n_bins`` (e.g. FD gives ~22 for n=600 N(0,1), while ctor n_bins=4). So the NaN code 4 silently collided with
    # regular real-data bin 4 - NaN observations got merged into a real bin, destroying the missingness signal and biasing every downstream MI / SU / MRMR score. Fix:
    # each column's NaN code is one past that column's highest regular code. Per-column scheme works because downstream MI estimators treat each column independently
    # and ``data.max(axis=0) + 1`` (line 1151) recomputes ``nbins`` per col.
    if per_col_bins is not None:
        nan_codes_per_col = np.asarray(per_col_bins, dtype=np.int64)
    else:
        # Legacy unsupervised path: discretize_2d_array can emit a real code == n_bins for some columns ([0..n_bins], n_bins+1 distinct codes), so a flat NaN code = ctor
        # n_bins collides with that real top bin and destroys the missingness signal - the same defect the adaptive branch fixes per-column. ``max(n_bins, col_real_max +
        # 1)`` keeps the NaN code at n_bins wherever it is already distinct (bit-identical to the prior behaviour) and only pushes it one past the real max for a
        # colliding column.
        col_real_max = data.max(axis=0).astype(np.int64) if data.size else np.zeros(arr.shape[1], dtype=np.int64)
        nan_codes_per_col = np.maximum(int(n_bins), col_real_max + 1)
    max_bin_after = int(nan_codes_per_col.max())
    if max_bin_after > np.iinfo(data.dtype).max:
        raise ValueError(
            f"separate_bin strategy needs dtype able to hold {max_bin_after}; "
            f"current dtype {data.dtype} max is {np.iinfo(data.dtype).max}. "
            "Pass a wider dtype to categorize_dataset."
        )
    # Per-column NaN code: broadcast across NaN-row positions.
    _rows, _c = np.where(_nan_mask)
    data[_rows, _c] = nan_codes_per_col[_c].astype(data.dtype)


def _array_has_nan(arr: np.ndarray, tile_rows: int = 65536) -> bool:
    """Whether the float array ``arr`` holds a NaN, with no temporary of the array's size (:func:`array_has_nan`); a non-float array has none."""
    from .._fast_host_ops import array_has_nan

    return array_has_nan(arr, tile_rows)


def _narrow_code_dtype(dtype: type, max_bins: int) -> type:
    """The dtype the numeric code matrix is allocated in: the smallest of int8 / int16 that holds every code (below ``max_bins``) and the dedicated NaN code (one past a column's highest
    regular code, so at most ``max_bins``), when that is narrower than the requested ``dtype``; ``dtype`` itself with ``MLFRAME_MRMR_COMPACT_CODES=0``. ``MRMR.fit`` narrows the finished
    matrix to the same type (``_compact_code_storage``); allocating it narrow removes the 4-byte-per-cell int32 matrix that exists only until then."""
    import os

    if os.environ.get("MLFRAME_MRMR_COMPACT_CODES", "1").strip().lower() in ("0", "false", "off", "no"):
        return dtype
    for narrow in (np.int8, np.int16):
        if int(max_bins) <= np.iinfo(narrow).max and np.dtype(narrow).itemsize < np.dtype(dtype).itemsize:
            return narrow
    return dtype


def _codes_with_fused(arr: np.ndarray, edges_per_col: list, code_dtype: Any, fused: "Optional[dict]") -> "np.ndarray | None":
    """The device codes of ``arr``: the columns whose codes came back with their edges (``fused``) are taken from there, the others go up for ``partition_codes_device``. The fused columns are used only when they
    are the larger part of the frame (else one pass over the whole frame is the cheaper call); ``None`` when the device declines."""
    from ._partition_codes_gpu import partition_codes_device

    done = fused.get("done") if fused else None
    if fused is None or done is None or int(done.sum()) * 2 < int(done.size):
        return cast("np.ndarray | None", partition_codes_device(arr, edges_per_col, code_dtype))
    rest = np.flatnonzero(~done)
    if not rest.size and np.dtype(code_dtype) == np.int8:
        return cast(np.ndarray, fused["codes"])
    # the fused codes are most of the frame: one contiguous (type-converting) copy of the whole matrix, the remaining columns overwritten below, replaces a gather of the kept columns out of a row-major matrix
    out: np.ndarray = np.array(fused["codes"], dtype=code_dtype, order="C", copy=True)
    if rest.size:
        part = partition_codes_device(take_columns(arr, rest), [edges_per_col[j] for j in rest], code_dtype)
        if part is None:
            return None
        out[:, rest] = part
    return out


def _discretize_with_binning(
    arr: np.ndarray, numerical_cols: list, binning: "BinningSpec", binning_kwargs: Optional[dict], y_for_strategy: "np.ndarray | pd.Series | None",
    cache_dir: Optional[str], dtype: type,
) -> tuple[np.ndarray, list]:
    """Per-column adaptive-bin discretisation (``binning``): edges per column, one batched searchsorted, padded to the global max bin count; returns ``(data, per_col_bins)``."""
    from .._adaptive_nbins import per_feature_edges
    _strategy_kwargs = {**binning.edge_kwargs(), **dict(binning_kwargs or {})}
    # Pass y if the scheme is supervised.
    _needs_y = binning.supervised
    _y_arr = None
    if _needs_y and y_for_strategy is not None:
        _y_arr = np.asarray(y_for_strategy).ravel()
    edges_per_col = None
    fused_codes: "Optional[dict]" = None
    if not _needs_y and cache_dir is None and binning.edge_method == "partition":
        # the quantile partition with a count rule of the row count alone: one device sort per column block gives every column's order statistics (host builder for the columns the plain recipe does not cover)
        from ._partition_edges_gpu import partition_edges_device

        from ._partition_codes_gpu import partition_codes_device_chosen

        # when the codes are made on the device too, the frame goes up once: the plain columns' codes come back with their edges (``fused``), only the other columns go up again
        if arr.dtype == np.float32 and partition_codes_device_chosen(int(arr.shape[0]) * int(arr.shape[1])):
            fused_codes = {}
        with fe_family_timer("stage:categorize_edges_device"):
            edges_per_col = partition_edges_device(arr, _strategy_kwargs, fused_codes)
    if edges_per_col is None and _needs_y and _y_arr is not None and cache_dir is None and binning.edge_method == "mdlp" and arr.dtype == np.float32:
        # the MDLP search: the columns whose root split the device screen rejects take their fallback edges (and, when the codes are made on the device, their codes) from one device sort
        from ._mdlp_edges_gpu import mdlp_edges_device
        from ._partition_codes_gpu import partition_codes_device_chosen

        fused_codes = {} if partition_codes_device_chosen(int(arr.shape[0]) * int(arr.shape[1])) else None
        with fe_family_timer("stage:categorize_edges_device"):
            edges_per_col = mdlp_edges_device(arr, _y_arr, _strategy_kwargs, fused_codes)
    if edges_per_col is None:
        with fe_family_timer("stage:categorize_edges_host"):
            edges_per_col = per_feature_edges(
                arr, y=_y_arr, method=binning.edge_method, cache_dir=cache_dir, **_strategy_kwargs,
            )
    # Dispatcher-level silent-degenerate-fallback guardrail: ``per_feature_edges`` already logs a per-column WARNING when a strategy returns empty edges for a column
    # with real variance (see its own guardrail), but ``categorize_dataset`` is the actual top-level entry MRMR.fit calls and it previously used ``edges_per_col``
    # completely blindly - an empty-edges column silently becomes an all-bin-0 column further down (the ``+inf``-padded searchsorted resolves every value to bin 0),
    # with NO signal at this call site. This is exactly how the MDLP overflow bug (3.0**n_classes -> inf, acceptance check always False) went undetected in
    # production: nothing at the entry point a caller actually watches ever surfaced it. Aggregate + name the affected columns here so a production fit's logs are
    # diagnosable without per-strategy vigilance, regardless of which strategy is selected.
    _degenerate_col_names: list = []
    for _j, _ej in enumerate(edges_per_col):
        if _ej is not None and hasattr(_ej, "size") and _ej.size == 0:
            _col_vals = arr[:, _j]
            _col_finite = _col_vals[np.isfinite(_col_vals)]
            if _col_finite.size and np.unique(_col_finite).size > 1:
                _degenerate_col_names.append(numerical_cols[_j] if _j < len(numerical_cols) else _j)
    if _degenerate_col_names:
        logger.warning(
            "categorize_dataset: binning=%s produced EMPTY bin edges for %d column(s) with real "
            "variance -- each collapses to a single degenerate bin (all rows share one code), silently "
            "destroying that column's MI signal for the rest of this fit: %s",
            binning.describe(), len(_degenerate_col_names), _degenerate_col_names[:20],
        )
    # Per-column searchsorted; pad to global max nbins.
    n_rows = arr.shape[0]
    n_cols = arr.shape[1]
    per_col_bins = [int(e.size + 1) for e in edges_per_col]
    max_bins = max(max(per_col_bins) if per_col_bins else 1, 1)
    # Validate the requested dtype can hold ``max_bins`` (matches the post-discretize NaN-bin overflow check below).
    if max_bins > np.iinfo(dtype).max:
        raise ValueError(
            f"binning={binning.describe()} produced {max_bins} bins which "
            f"exceeds dtype {dtype} max {np.iinfo(dtype).max}. "
            f"Use a wider dtype or constrain the strategy (e.g. knuth_m_max_cap=64)."
        )
    data: np.ndarray = np.empty((n_rows, n_cols), dtype=_narrow_code_dtype(dtype, max_bins))
    # BATCHED: pad every column's interior-edge vector to the SAME length (``n_edges_max``, already implied by ``max_bins`` above) with ``+inf`` sentinels, then run
    # ONE ``_searchsorted_2d_right_njit_parallel`` call over the padded (n_edges_max, n_cols) matrix instead of a per-column ``np.searchsorted`` Python-dispatch
    # loop - this file's own prior comment flagged this exact gap ("max_bins is already computed one line above"). Padding is safe: ``side='right'`` counts edges <=
    # v, and a finite v is never >= +inf, so padding entries are never counted - identical to the per-column call with that column's OWN (shorter) edge vector. A
    # column with ``ej.size == 0`` is an all-``+inf`` row: every comparison resolves to bin 0, matching the original explicit ``data[:, j] = 0`` branch exactly. NaN
    # never reaches this call (``_handle_missing`` above unconditionally fills or raises on NaN for every strategy), so the kernel's separate
    # NaN-walks-to-``len(edges)`` contract - which WOULD differ under padding - never engages here.
    # PARALLEL (not the serial ``nogil`` twin): measured - the serial kernel is a WASH-TO-SLIGHT-LOSS against numpy's per-column ``searchsorted`` (0.83-1.26x across
    # n=20k-100k, p=200-4000; numpy's C binary search is already fast per call, so a single-threaded scalar njit loop doesn't beat it) while the ``prange``-parallel
    # twin is a consistent 6-10x win at the same scales. Safe here (unlike the
    # FE pair-search hot path, which must stay serial to avoid nesting under joblib ``backend="threading"``):
    # ``categorize_dataset`` has exactly ONE call site (``_fit_impl_core.py``, ``MRMR.fit``'s top-level
    # entry, before any joblib worker spawns), so there is no nested-parallelism hazard.
    n_edges_max = max((int(e.size) for e in edges_per_col), default=0)
    edges_padded = np.full((n_edges_max, n_cols), np.inf, dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    for j, ej in enumerate(edges_per_col):
        if ej.size:
            edges_padded[: ej.size, j] = ej
    from ._kernels import _searchsorted_2d_right_njit_parallel
    # ``arr`` passed at its NATIVE dtype (float32 or float64): the kernel promotes per-element against the float64 edges, byte-identical to pre-upcasting the whole
    # column (see the kernel's own docstring) - avoids an (n_rows, n_cols) float64 copy on top of the input buffer. Reachable from the FE pair sweep's threaded paths;
    # see mlframe._numba_parallel_guard.
    from ._partition_codes_gpu import partition_codes_device_chosen

    if arr.dtype == np.float32 and n_edges_max and partition_codes_device_chosen(n_rows * n_cols):
        with fe_family_timer("stage:categorize_codes_device"):
            _dev_codes = _codes_with_fused(arr, edges_per_col, data.dtype, fused_codes)  # the same codes from the device (None: it declined, the host kernel runs)
        if _dev_codes is not None:
            return _dev_codes, per_col_bins
    with parallel_kernel_entry():
        # The codes are written straight into ``data`` (their values are below ``max_bins``, validated against ``dtype`` above): no (n_rows, n_cols) int64 temporary and no cast pass.
        _searchsorted_2d_right_njit_parallel(edges_padded, arr, data)
    return data, per_col_bins


_FLOAT32_EXACT_INT = 2**24  # integers above this are not all representable in float32


# Intentional float64: accessor for the polars Float64 dtype used by the 2^24 integer-range check
def pl_float64() -> Any:
    """polars Float64 (imported lazily)."""
    import polars as pl

    return pl.Float64


def _column_as(df, c, dt) -> np.ndarray:
    """``df[c].to_numpy(dtype=dt, na_value=np.nan)`` of a pandas frame; a numpy-backed column is read from its block (a view when it already is ``dt``) without the Series ``df[c]``."""
    from mlframe.feature_selection.filters._fe_frame_ops import _pandas_column_array

    arr = _pandas_column_array(df, c)
    if type(arr) is np.ndarray and arr.dtype.kind in "fiub":
        return np.asarray(arr.astype(dt, copy=False))
    return np.asarray(df[c].to_numpy(dtype=dt, na_value=np.nan))


def _integer_column_extremes(df: Any, c: Any, is_polars: bool) -> "tuple[Any, Any, bool] | None":
    """``(min, max, integer dtype)`` of column ``c`` when it is an integer or a double-precision column (the columns a float32 cast can collide), else ``None``."""
    if not is_polars:
        from mlframe.feature_selection.filters._fe_frame_ops import fe_column_dtype

        # the dtype test first, from the column's backing array: ``df[c]`` built a Series for every column, and a float32 frame has no column this scan reads
        _dt_c = fe_column_dtype(df, c)
        # a numpy dtype is never a nullable ``Int``/``UInt``: its name is built only for the extension dtypes (str() of 10008 float32 dtypes was 0.09 s)
        # Intentional float64: the 2^24 integer-range check inspects float64 columns
        if not (_dt_c.kind in "iu" or _dt_c == np.float64 or (not isinstance(_dt_c, np.dtype) and str(_dt_c).startswith(("Int", "UInt")))):
            return None
    col = df[c] if not is_polars else df.get_column(c)
    if is_polars:
        is_int = col.dtype.is_integer()
        # Intentional float64: the 2^24 integer-range check inspects float64 columns
        if not (is_int or col.dtype == pl_float64()):
            return None
    else:
        is_int = col.dtype.kind in "iu" or str(col.dtype).startswith(("Int", "UInt"))
        # Intentional float64: the 2^24 integer-range check inspects float64 columns
        if not (is_int or col.dtype == np.float64):
            return None
    return col.min(), col.max(), bool(is_int)


def _large_integer_bounds(df: Any, c: Any, is_polars: bool) -> "tuple[int, int] | None":
    """``(min, max)`` as integers of column ``c`` when it holds only integers and a value beyond float32's exact range (2^24), else ``None`` (the column casts exactly, or is not integer-valued)."""
    got = _integer_column_extremes(df, c, is_polars)
    if got is None:
        return None
    lo, hi, is_int = got
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi) or (isinstance(lo, float) and not np.isfinite(lo)) or (isinstance(hi, float) and not np.isfinite(hi)):
        return None
    if max(abs(float(lo)), abs(float(hi))) <= _FLOAT32_EXACT_INT:
        return None
    if not is_int:
        # a float64 column holding integers (a densified nullable Int64 id, an epoch time read as float) collides the same way; other large floats are the accepted float32 relaxation
        col = df[c] if not is_polars else df.get_column(c)
        # Intentional float64: exact integer test needs full double values
        vals = col.to_numpy() if is_polars else col.to_numpy(dtype=np.float64, na_value=np.nan)
        fin = vals[np.isfinite(vals)]
        if fin.size == 0 or not np.array_equal(fin, np.floor(fin)) or float(hi) - float(lo) >= 2.0**53:
            return None
    return int(lo), int(hi)


def _exact_integer_columns(df, numerical_cols: list, dt, is_polars: bool):
    """``(df, dt)`` such that casting the integer columns of ``df`` to ``dt`` keeps every distinct value distinct.

    The numeric block is cast to the fit's float dtype (float32 by default), where integers above 2^24 collide: five epoch timestamps one second apart became one value
    and the column one constant code, losing a column that determined the target. An integer column whose values exceed 2^24 but whose range does not is shifted by its
    minimum (exact in int64; order and ties are unchanged, so the codes are the same as an exact cast would give); when even the range exceeds 2^24 the whole block is
    cast to double instead. Other columns and frames without such columns come back unchanged."""
    if np.dtype(dt).itemsize >= 8 or not numerical_cols:
        return df, dt
    shifts: dict = {}
    for c in numerical_cols:
        bounds = _large_integer_bounds(df, c, is_polars)
        if bounds is None:
            continue
        lo, hi = bounds
        if hi - lo > _FLOAT32_EXACT_INT:
            logger.info("categorize_dataset: integer column %r spans more than 2^24; binning the numeric block in double so its values stay distinct", c)
            return df, np.float64  # Intentional float64: the integer range does not fit float32's exact range
        shifts[c] = lo
    if not shifts:
        return df, dt
    if is_polars:
        import polars as pl

        df = df.with_columns([((pl.col(c).cast(pl.Int64) if df.schema[c].is_integer() else pl.col(c)) - lo).alias(c) for c, lo in shifts.items()])
    else:
        df = df.copy(deep=False)
        for c, lo in shifts.items():
            col = df[c]
            # Intentional float64: shifts float64 integer-valued columns, exact below 2^53
            if col.dtype == np.float64:
                df[c] = col - float(lo)  # exact: integers below 2^53 and their differences are exact in double
            else:
                df[c] = col.astype("Int64" if str(col.dtype).startswith(("Int", "UInt")) else np.int64) - lo
    return df, dt


# the raw float block staged per pass of categorize_dataset: 256 MB at 1M rows was one allocation the commit limit refused (1M x 1000 on a 16 GB host)
_NUMERIC_BLOCK_BYTES = 64 * 1024 * 1024
"""Bytes of the float copy of one block of numeric columns in ``categorize_dataset``: a frame wider than this goes through in column blocks, so the copy of the whole frame (3.4 GB at 500000 x 1715 float32) never exists."""


def _pooled_codes(df: Any, numerical_cols: list, binning: Any, binning_kwargs: Optional[dict], missing_strategy: str) -> dict:
    """The stored bin codes of the lazy engineered columns among ``numerical_cols`` whose pool serves this binning (``_lazy_bin_pool``), by name: their values are not materialised. Empty when the pool is
    off, the binning is not one it serves, or the frame has no lazy column."""
    from .._lazy_bin_pool import bin_pool_enabled, pool_spec_key
    from .._lazy_engineered import LazyEngineeredDtype

    if not bin_pool_enabled() or not hasattr(df, "dtypes"):
        return {}
    key = pool_spec_key(binning, binning_kwargs, missing_strategy)
    if key is None:
        return {}
    wanted = set(numerical_cols)
    out: dict = {}
    for name, dt in df.dtypes.items():
        if name not in wanted or not isinstance(dt, LazyEngineeredDtype):
            continue
        hit = df[name].array.bin_codes(key)
        if hit is not None:
            out[name] = hit
    return out


def _merge_pooled_codes(data: "np.ndarray | None", rest_cols: list, pooled: dict, all_cols: list, n_rows: int, dtype: type) -> np.ndarray:
    """The code matrix of ``all_cols``: the columns of ``data`` (``rest_cols``) and the pooled codes, in the frame's order and the narrowest type that holds both."""
    pooled_max = max(int(edges.size) + 1 for edges, _ in pooled.values())
    out_dtype: np.dtype = np.dtype(_narrow_code_dtype(dtype, pooled_max))
    if data is not None:
        out_dtype = np.result_type(out_dtype, data.dtype)
    # the columns are put together as the ROWS of a (k, n) matrix (every copy contiguous; the data block's columns by the tiled transpose) and the result is made by one tiled transpose: a strided
    # write or read per column cost a cache line an element, 15 s at 500000 rows x 3000 columns
    from .._fast_host_ops import _scatter_columns_to_rows_inner

    # built in blocks of rows: each block is assembled as (k, block) and transposed into its rows of the result, so the
    # full (k, n) staging copy never exists next to the (n, k) result (both were held at 500000 x 1123 int8: 2 x 535 MB)
    at = {c: j for j, c in enumerate(rest_cols)}
    from_data = [(j, at[c]) for j, c in enumerate(all_cols) if c not in pooled]
    src_idx = np.asarray([src for _dst, src in from_data], dtype=np.int64)
    dst_idx = np.asarray([dst for dst, _src in from_data], dtype=np.int64)
    if from_data:
        assert data is not None
        data = np.ascontiguousarray(data)
    out = np.empty((n_rows, len(all_cols)), dtype=out_dtype)
    block_rows = min(n_rows, 1 << 16)
    for i0 in range(0, n_rows, block_rows):
        i1 = min(i0 + block_rows, n_rows)
        part = np.empty((len(all_cols), i1 - i0), dtype=out_dtype)
        for j, c in enumerate(all_cols):
            if c in pooled:
                part[j] = pooled[c][1][i0:i1]
        if from_data:
            assert data is not None  # checked before the loop; narrows the type here
            _scatter_columns_to_rows_inner(data[i0:i1], src_idx, dst_idx, part)
        out[i0:i1] = part.T
    return out


def _codes_in_blocks(codes_of: Any, cols: list, block_cols: int, stack_of: "Callable[[list], Any] | None" = None) -> np.ndarray:
    """The code matrix of ``cols`` made in blocks of ``block_cols`` columns, each written into the final matrix as it is made (``np.concatenate`` of the list held the blocks AND the result, 2 x 477 MB of
    int8 codes at 500000 x 1000); the matrix takes the widest code type any block needed, the one a single pass would have chosen, and is widened only when a later block needs more than the first.

    ``stack_of``: the host copy of a block's columns, made on a worker thread for the next block while ``codes_of(block, stacked)`` bins the current one (its edges run on the device). Serial, the
    copy of each block waited for the previous block's binning: 1.0 s of the 7.9 s at 100000 x 10000 with the card idle meanwhile.
    """
    if len(cols) <= block_cols:
        return codes_of(cols)  # type: ignore[no-any-return]
    blocks = [cols[c0 : c0 + block_cols] for c0 in range(0, len(cols), block_cols)]
    if stack_of is None:
        return _write_blocks((codes_of(b) for b in blocks), len(cols))
    from concurrent.futures import ThreadPoolExecutor

    def _parts() -> Any:
        """The codes of each block, the next block stacked meanwhile."""
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlframe-codes-stack") as ex:
            nxt = ex.submit(stack_of, blocks[0])
            for i, b in enumerate(blocks):
                stacked = nxt.result()
                if i + 1 < len(blocks):
                    nxt = ex.submit(stack_of, blocks[i + 1])
                part = codes_of(b, stacked)
                del stacked
                yield part

    return _write_blocks(_parts(), len(cols))


def _write_blocks(parts: Any, width: int) -> np.ndarray:
    """The column blocks of ``parts`` (an iterable of ``(n, k_i)`` code arrays, ``width`` columns in all) written side by side into one matrix of the widest code type any of them needed.

    Each block is written by the row-parallel :func:`put_column_run` on a worker thread while ``parts`` makes the next block (one write in flight): the serial strided copy in the consuming
    loop was 0.6 s of a 100000 x 10000 fit with the producer, whose binning runs on the device, waiting for it."""
    from concurrent.futures import ThreadPoolExecutor

    from .._fast_host_ops import put_column_run

    data = None
    at = 0
    pending = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlframe-codes-write") as ex:
        for part in parts:
            if pending is not None:
                pending.result()
                pending = None
            if data is None:
                data = np.empty((part.shape[0], width), dtype=part.dtype)
            elif np.result_type(data.dtype, part.dtype) != data.dtype:
                data = data.astype(np.result_type(data.dtype, part.dtype))
            pending = ex.submit(put_column_run, data, at, np.ascontiguousarray(part, dtype=data.dtype))
            at += part.shape[1]
            del part
        if pending is not None:
            pending.result()
    assert data is not None  # more columns than one block: at least two blocks ran
    return data


def _row_count(df: Any) -> int:
    """Rows of a pandas or polars frame."""
    return int(df.height) if hasattr(df, "height") else len(df)


@fe_timed("stage:categorize_dataset")
def _split_column_kinds(df: Any, is_polars: bool) -> "tuple[list, Optional[list]]":
    """The numeric column names of ``df`` and, for a polars frame, the categorical ones (``None`` for pandas, whose categoricals are found by the factoriser)."""
    if is_polars:
        return [name for name, dt in df.schema.items() if not _is_polars_categorical_dtype(dt)], [name for name, dt in df.schema.items() if _is_polars_categorical_dtype(dt)]
    with fe_family_timer("stage:categorize_detect_dtypes"):
        return df.head(5).select_dtypes(exclude=("category", "object", "string", "bool")).columns.values.tolist(), None


def _numeric_block(df: Any, cols: list, is_polars: bool, dt: Any, stacked: "np.ndarray | None", stack_of: Any) -> np.ndarray:
    """The float matrix of the numeric columns ``cols`` of ``df`` in dtype ``dt``; ``stacked``: the copy ``stack_of`` made ahead for a wide pandas block."""
    if is_polars:
        # An all-categorical polars frame (no numeric columns) makes df.select([]).to_numpy() collapse to shape (0, 0)
        # - ZERO rows - so the later per-column np.append(numeric, categorical) raises a row-count mismatch. Build an
        # explicit (n_rows, 0) array instead so the categorical branch initialises/extends a full-height matrix (pandas already yields (n, 0) here).
        if cols:
            return np.asarray(df.select(cols).to_numpy().astype(dt, copy=False))
        return np.empty((df.height, 0), dtype=dt)
    if len(cols) > 8:
        # the columns are stacked as the rows of a (k, n) array and handed on as its transpose (column-major, every column contiguous): ``DataFrame.to_numpy`` interleaved them one strided column at a
        # time (0.27 GB/s) and the per-column cache then transposed the result back (the same again)
        return stacked if stacked is not None else np.asarray(stack_of(cols))
    return np.asarray(df[cols].to_numpy(dtype=dt, na_value=np.nan))


def _block_has_nan(arr: np.ndarray, nan_of: dict) -> bool:
    """Whether the numeric block ``arr`` holds a NaN: the flag the stacking worker recorded in ``nan_of`` for this very block, else a scan. A block with a NaN loses its device copy (the
    missing-value fill changes the host block, so the copy is no longer the block)."""
    known = nan_of.pop(id(arr), None)
    any_nan = known[1] if known is not None and known[0]() is arr else _array_has_nan(arr)
    if any_nan:
        forget_rows_mirror(arr)
    return bool(any_nan)


def categorize_dataset(
    df: pd.DataFrame | pl.DataFrame | pl.LazyFrame,
    method: str = "quantile",
    n_bins: int = 4,
    min_ncats: int = 50,
    dtype: type = np.int16,
    missing_strategy: str = "fillna_zero",
    binning: "Optional[BinningSpec]" = None,
    binning_kwargs: Optional[dict] = None,
    y_for_strategy: np.ndarray | pd.Series | None = None,
    cache_dir: Optional[str] = None,
    max_categorical_cardinality: Optional[int] = None,
    categorical_fold_min_support: Optional[int] = None,
    categorical_fold_target: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Convert a DataFrame into an ordinal-encoded ``(n_samples, n_features)`` array. Accepts pandas or polars (DataFrame or LazyFrame - materialised at the
    boundary). ``missing_strategy`` controls NaN handling: see :func:`_handle_missing`."""
    from . import (
        _handle_missing,
        _maybe_collect_lazy,
        discretize_2d_array,
    )

    with fe_family_timer("stage:categorize_collect_lazy"):
        df = _maybe_collect_lazy(df)
    if binning is not None and binning.is_fixed:
        method, n_bins = binning.scheme, binning.fixed_nbins  # ``nbins_rule='fixed'``: the fixed-count discretiser with the scheme as its partition

    data: np.ndarray | None = None

    try:
        import polars as pl
        _is_polars = isinstance(df, pl.DataFrame)
    except ImportError:
        _is_polars = False

    numerical_cols, categorical_cols_detected = _split_column_kinds(df, _is_polars)

    _dt = _discretize_input_dtype()
    with fe_family_timer("stage:categorize_exact_integer_scan"):
        df, _dt = _exact_integer_columns(df, numerical_cols, _dt, _is_polars)
    from ._rows_ahead import rows_ahead_chosen, rows_ahead_plan

    _ahead, _alloc = rows_ahead_plan(binning, cache_dir, _dt, y_for_strategy)  # the block's edges may run on the device: send it there from the stacking worker
    _nan_of: dict = {}  # id(stacked block) -> (weak reference to it, whether it holds a NaN): the scan made on the stacking worker

    def _stack_of(cols: list) -> "np.ndarray | None":
        """The float copy ``_codes_of`` makes of a pandas block of more than 8 columns (``None`` for other frames and narrow blocks, which ``_codes_of`` reads itself), with its NaN scan and,
        when the device edge search takes the block, its device copy (``_rows_ahead``)."""
        if _is_polars or len(cols) <= 8:
            return None
        import weakref

        from .._fast_host_ops import rows_of_columns

        with fe_family_timer("stage:categorize_stack_columns"):
            columns = [_column_as(df, c, _dt) for c in cols]
            rows = None
            if _ahead and rows_ahead_chosen(binning, _row_count(df), len(cols)):
                from ._rows_ahead import stacked_rows_on_device

                rows = stacked_rows_on_device(columns, _alloc)
            if rows is None:
                rows = rows_of_columns(columns)
            stacked: np.ndarray = rows.T
            _nan_of[id(stacked)] = (weakref.ref(stacked), _array_has_nan(rows))  # off the binning thread, which waits for the card meanwhile
            return stacked

    def _codes_of(cols: list, stacked: "np.ndarray | None" = None) -> np.ndarray:
        """The codes of the numeric columns ``cols``: their float copy lives only inside this call, so a wide frame goes through in column blocks (each column is discretised on its own).
        ``stacked``: that copy made ahead by ``_stack_of`` (on a worker thread, beside the previous block's binning)."""
        arr = _numeric_block(df, cols, _is_polars, _dt, stacked, _stack_of)

        # Snapshot the NaN positions BEFORE _handle_missing rewrites them: the "separate_bin" strategy fills NaN with the column median so np.percentile produces clean
        # edges, then we overwrite the same positions in the discretized output with bin=n_bins (max+1 per column). Net effect: NaN gets its own honest category that MI
        # estimators see correctly. Include 'propagate' alongside 'separate_bin' so NaN positions get re-routed to the dedicated NaN bin instead of silently colliding
        # with the top real bin via np.searchsorted(NaN -> ej.size). A frame without a NaN needs neither the mask (500 MB of booleans at 500000 x 1000, alive for the
        # whole categorisation) nor the fill: ``_handle_missing`` returns ``arr`` untouched then, whatever the strategy. The check runs in row tiles, so no full-size
        # temporary is made to answer it.
        with fe_family_timer("stage:categorize_nan_scan"):
            _any_nan = _block_has_nan(arr, _nan_of)
        _nan_mask = np.isnan(arr) if (_any_nan and missing_strategy in ("separate_bin", "propagate") and arr.size > 0) else None

        # Unified NaN handling for both pandas and polars. Pass the already-computed ``_nan_mask`` (when
        # available) so _handle_missing does not rescan ``arr`` for NaN a second time.
        if _any_nan:
            arr = _handle_missing(arr, strategy=missing_strategy, nan_mask=_nan_mask)
        elif not _is_polars and arr.ndim == 2 and arr.shape[1] == len(cols):
            register_matrix(arr, df, list(cols))  # the frame store serves the device upload of these columns (a matrix with a filled NaN is not the frame's column)

        # per-column adaptive bin chooser. When ``binning`` is a per-column spec (not ``None`` and not ``nbins_rule='fixed'``), compute per-column edges via the
        # _adaptive_nbins dispatcher, apply them with np.searchsorted, and pad to the global max nbins so downstream MRMR sees a uniform-nbins matrix.
        #
        # PERF NOTE: the unsupervised path below (``binning`` None or fixed -> _discretize_2d_array_col_cached -> discretize_2d_array) ALREADY routes to the CUDA quantile
        # kernel where it wins (measured 2.89x: 1276ms->442ms on the (20000,2000) discretize op; size-gated via _DISCRETIZE_SPEC). The SUPERVISED path here
        # (mdlp/optimal_joint/...) has NO GPU kernel - measured ~10.5s at (20000,2000) (~52s extrapolated to 100k) vs ~3.4s for the CUDA-eligible quantile path. A CUDA
        # MDLP would be a large NEW recursive-supervised kernel; it is DEFERRED behind the dominant Fleuret CMI redundancy loop (~290s at 100k) which the batched-CUDA CMI
        # kernel attacks first. A cheaper interim lever (column-parallelising per_feature_edges) is a candidate if MDLP discretization becomes the wall.
        per_column_edges = binning is not None and not binning.is_fixed
        if per_column_edges and binning is not None:
            with fe_family_timer("stage:categorize_with_binning"):
                data, per_col_bins = _discretize_with_binning(arr, cols, binning, binning_kwargs, y_for_strategy, cache_dir, dtype)
        else:
            # Unsupervised numeric path: each column binned independently of others AND of the target, so per-column
            # codes are cached cross-instance (huge win across a suite's many targets on one feature frame). Bit-identical.
            data = _discretize_2d_array_col_cached(
                arr, n_bins=n_bins, method=method, min_ncats=min_ncats, dtype=dtype,
                discretize_2d_array=discretize_2d_array,
            )

        if _nan_mask is not None and _nan_mask.any():
            _assign_nan_bin_codes(data, _nan_mask, per_col_bins if per_column_edges else None, n_bins, arr)
        forget_rows_mirror(arr)  # the block's edges and codes are made: its device copy goes now, not with the block
        return data

    all_numerical_cols = numerical_cols
    with fe_family_timer("stage:categorize_pooled_codes"):
        pooled = {} if _is_polars else _pooled_codes(df, numerical_cols, binning, binning_kwargs, missing_strategy)
    if pooled:
        numerical_cols = [c for c in numerical_cols if c not in pooled]
    block_cols = max(1, int(_NUMERIC_BLOCK_BYTES // max(1, _row_count(df) * np.dtype(_dt).itemsize)))
    with fe_family_timer("stage:categorize_codes_in_blocks"):
        data = None if (pooled and not numerical_cols) else _codes_in_blocks(_codes_of, numerical_cols, block_cols, None if _is_polars else _stack_of)
    if pooled:
        data = _merge_pooled_codes(data, numerical_cols, pooled, all_numerical_cols, _row_count(df), dtype)
        numerical_cols = all_numerical_cols

    with fe_family_timer("stage:categorize_factorize_categorical"):
        categorical_cols, new_vals = _factorize_categorical_columns(_is_polars, categorical_cols_detected, df, pl, max_categorical_cardinality, categorical_fold_min_support, categorical_fold_target)
    with fe_family_timer("stage:categorize_encode_categorical"):
        data, dtype = _encode_categorical_block(categorical_cols, new_vals, missing_strategy, dtype, data)

    # ``data.max(axis=0)`` raises on an empty reduction axis (0 columns OR 0 rows): return a typed empty result so callers
    # get a consistent ``(data, cols, nbins)`` triple instead of an opaque reduction ValueError.
    if data is None or data.size == 0:
        n_rows = data.shape[0] if data is not None else 0
        n_cols = len(numerical_cols) + len(categorical_cols)
        empty = data if data is not None else np.empty((n_rows, n_cols), dtype=dtype)
        _log_numeric_code_cache_occupancy()
        return empty, numerical_cols + categorical_cols, np.zeros(n_cols, dtype=np.int64)

    with fe_family_timer("stage:categorize_nbins_max"):
        nbins = data.max(axis=0).astype(np.int64) + 1

    _log_numeric_code_cache_occupancy()
    return data, numerical_cols + categorical_cols, nbins


def _fold_cap(max_categorical_cardinality, min_support, fold_by_target=False) -> "int | None":
    """The cardinality cap handed to ``cap_categorical_cardinality``: the configured one, or (when only ``min_support`` asks for a fold) a cap no column reaches."""
    if max_categorical_cardinality is not None and max_categorical_cardinality != 0:
        return int(max_categorical_cardinality)
    return 2**31 - 1 if min_support or fold_by_target else None


def _factorize_categorical_columns(_is_polars, categorical_cols_detected, df, pl, max_categorical_cardinality, categorical_fold_min_support=None, categorical_fold_target=None):
    """Factorize the categorical columns (polars-detected or pandas-selected) into integer codes; levels thinner than ``categorical_fold_min_support`` rows (when given) are folded with the rare tail."""
    from mlframe.feature_selection.filters.discretization import (
        _multi_col_factorize_native,
    )

    if _is_polars:
        if categorical_cols_detected:
            cast_exprs = []
            for c in categorical_cols_detected:
                dt = df.schema[c]
                if dt == pl.Boolean:
                    cast_exprs.append(pl.col(c).cast(pl.Int64).fill_null(-1))
                elif dt in (pl.Utf8, pl.String):
                    cast_exprs.append(pl.col(c).cast(pl.Categorical).to_physical().cast(pl.Int64).fill_null(-1))
                else:
                    cast_exprs.append(pl.col(c).to_physical().cast(pl.Int64).fill_null(-1))
            _coded = df.select(cast_exprs)
            categorical_cols = categorical_cols_detected
            new_vals = _coded.to_numpy()
            _cap = _fold_cap(max_categorical_cardinality, categorical_fold_min_support, categorical_fold_target is not None)
            if _cap is not None:
                # Fold the rare-category tail so the polars path honors the cap exactly like the pandas branch below;
                # cap_categorical_cardinality needs float64 to write the remapped codes (physical codes are unsigned).
                from mlframe.feature_selection.filters.discretization import cap_categorical_cardinality
                new_vals = cap_categorical_cardinality(new_vals.astype(_crit_np_dtype(), copy=False), _cap, min_support=categorical_fold_min_support, target_codes=categorical_fold_target)
        else:
            categorical_cols = []
            new_vals = None
    else:
        categorical_factors = df.select_dtypes(include=("category", "object", "string", "bool"))
        categorical_cols = []
        if categorical_factors.shape[1] > 0:
            categorical_cols = categorical_factors.columns.values.tolist()
            new_vals = _multi_col_factorize_native(categorical_factors)
            _cap = _fold_cap(max_categorical_cardinality, categorical_fold_min_support, categorical_fold_target is not None)
            if _cap is not None:
                from mlframe.feature_selection.filters.discretization import cap_categorical_cardinality
                new_vals = cap_categorical_cardinality(new_vals, _cap, min_support=categorical_fold_min_support, target_codes=categorical_fold_target)
        else:
            new_vals = None
    return categorical_cols, new_vals


def _encode_categorical_block(categorical_cols, new_vals, missing_strategy, dtype, data):
    """Encode the categorical block of the dataset."""
    if categorical_cols and new_vals is not None:
        # The categorical block bypassed ``missing_strategy`` entirely. ``_multi_col_factorize_native`` / ``pd.factorize`` / ``.cat.codes`` emit ``-1`` for NaN, which
        # then silently flowed into the joint-histogram allocator and got negative-index wrapped to the LAST real category bin (or, under unsigned dtype, wrapped to
        # 2^bits - 1 = a phantom huge category).
        # Net effect: NaN observations silently merged with the largest real category, biasing every MI / SU / MRMR score on columns with NaN in pd.Categorical / object /
        # string / bool columns. Sibling of iter 9 (numeric NaN bin collision) and iter 11 (propagate strategy silent merge).
        #
        # Fix: shift codes by +1 so NaN sentinel becomes 0 and real categories become 1..K. Under ``missing_strategy='separate_bin'`` (the default) this gives NaN its own
        # honest bin. Under 'fillna_zero' the shift is equivalent: NaN ends up at bin 0 which any downstream code reading "0 = first category" treats uniformly. Under
        # 'raise', refuse if any -1 sentinel present.
        if _missing_strategy_str := str(missing_strategy):
            _has_nan = bool((new_vals < 0).any())
            if _has_nan and _missing_strategy_str == "raise":
                _nan_cnt = int((new_vals < 0).sum())
                raise ValueError(
                    f"categorize_dataset: {_nan_cnt} NaN value(s) in " f"categorical column(s) {categorical_cols} with " f"missing_strategy='raise'."
                )
            if _has_nan:
                # Shift +1: -1 -> 0, k -> k+1. Cast back to dtype after shift (the shift increases the max by 1; auto-promote below catches dtype overflow on the new max).
                new_vals = new_vals + 1
        # An empty block (0 rows) has no codes to bound; skip the overflow check whose ``.max(axis=0)`` would raise on the empty reduction axis.
        global_max = int(new_vals.max(axis=0).max()) if new_vals.size else -1
        max_cats = new_vals.max(axis=0) if new_vals.size else None
        if global_max > np.iinfo(dtype).max:
            assert max_cats is not None  # global_max > 0 implies new_vals.size > 0
            for _candidate in (np.int16, np.int32, np.int64):
                if global_max <= np.iinfo(_candidate).max:
                    log_throttle(
                        logger,
                        "discretization_dataset_dtype_auto_promoted",
                        logging.WARNING,
                        "categorize_dataset: %d category code(s) exceeded dtype %s; auto-promoting to %s to avoid silent wraparound.",
                        int((max_cats > np.iinfo(dtype).max).sum()),
                        dtype,
                        _candidate,
                    )
                    dtype = _candidate
                    break
            else:
                raise ValueError(f"categorize_dataset: category cardinality {global_max} exceeds int64 max; cannot encode.")
        new_vals = new_vals.astype(dtype)

        if data is None:
            data = new_vals
        else:
            # Single merge of the numeric block + the one categorical block (not a loop). np.concatenate is
            # np.append without its internal ravel/reshape wrapper - one alloc + two block copies either way.
            # bench-attempt-rejected (bench_discretize_dataset_merge.py): a preallocated-empty + two-slice write is a wash (identical alloc+copies); the only real win is an
            # out=-slice discretiser writing the numeric block straight into the combined buffer, deferred (touches the cached discretiser).
            data = np.concatenate([data, new_vals], axis=1)
    return data, dtype
