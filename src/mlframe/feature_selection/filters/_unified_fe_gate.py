"""Two-tier information-theoretic gates for the recipe-emitting FE mechanisms (Layer 91, 2026-06-01).

Four FE mechanisms emit engineered columns from a per-source / per-pair / per-group enumeration with NO relevance gate of their own:

* Layer 33 K-fold target encoding (``_target_encoding_fe``)
* Layer 34 count / frequency / cat-num residual (``_count_freq_interaction_fe``)
* Layer 37 missingness indicator / count / pattern (``_missingness_fe``)
* Layer 38 ratio / grouped-delta / lagged-diff (``_ratio_delta_fe``)

Their pools grow combinatorially: 50 categorical columns -> 50 count-encoded columns, p numeric columns -> p*(p-1) ratio columns, and so on. Every emitted
column then flows into MRMR's relevance / redundancy screen, inflating its work and (on small n) admitting noise survivors. This module adds two independent
gates the wrappers / MRMR.fit opt into.

Tier 1 - LOCAL MI FLOOR (cheap, per-mechanism)
-----------------------------------------------
``local_mi_gate`` scores every freshly-emitted engineered column by plug-in ``MI(candidate; y)`` (reusing ``_orthogonal_univariate_fe._mi_classif_batch``) and
drops any whose MI falls below a noise floor. The floor is anchored on the RAW baseline MI distribution (median + ``mad_mult`` * MAD of the raw columns' MI),
NOT on the engineered columns - the Layer 90 lesson: an engineered-pool-relative floor moves with the pool and lets a pool of uniformly-weak columns set its own
low bar. After flooring, the top-``top_k`` survivors by MI are kept (bounding the pool even when many columns clear the floor).

Tier 2 - UNIFIED SECOND-PASS CMI GATE (cross-mechanism)
--------------------------------------------------------
``unified_second_pass_gate`` runs a greedy conditional-MI selection over ALL engineered columns (regardless of which mechanism emitted them), conditioning on a
running support that starts from the raw signal. An engineered column is
dropped when ``CMI(col; y | already_selected) < threshold`` - i.e. it adds no
new information beyond what raw columns + earlier-selected engineered columns already carry. This catches CROSS-mechanism redundancy that no single mechanism's
local gate can see: ``count(cat_a)`` and ``freq(cat_a)`` are an affine transform of each other (identical bin pattern), so once one is seated the other's CMI
collapses to ~0 and it is dropped.

Both gates are pure functions of (engineered X, y, raw column names). They return the SUBSET of engineered column names to KEEP; the caller drops the rest. They
never reference y at transform time (they run only at fit).
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

from mlframe.feature_selection.filters._fe_frame_ops import fe_column_is_numeric, fe_column_values
from typing import cast
import logging
import threading
from typing import Any, Callable, Optional
from collections.abc import Sequence

import numpy as np

from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from ._fast_host_ops import count_distinct_int
from ._y_encoding import FEW_CLASSES_MAX, _has_more_distinct_than
from ._fe_frame_ops import is_pandas, is_polars
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "raw_mi_noise_floor",
    "local_mi_gate",
    "unified_second_pass_gate",
]


# ---------------------------------------------------------------------------
# Tier 1: local MI floor
# ---------------------------------------------------------------------------


_COERCE_Y_MEMO: dict = {}
# This and _RAW_MI_FLOOR_MEMO below used the unlocked `if len(cache) > N: cache.pop(next(iter(cache)))` eviction idiom - the exact race class the codebase already
# fixed elsewhere (_MRMR_FIT_CACHE_LOCK in _fit_impl_core.py, _fe_family_timing.py's _LOCK) for concurrent MRMR.fit() calls (multi-target discovery, service
# workers), a documented supported pattern. Two threads racing the same eviction step could both resolve next(iter(cache)) to the same key, one pops it, the
# second's pop on the now-missing key raises KeyError uncaught out of these FE gate calls.
_FE_GATE_MEMO_LOCK = threading.Lock()


def _coerce_y_classes(y) -> np.ndarray:
    """Promote y to a dense int64 class array (binary / multiclass). Continuous y is quantile-binned into 10 bins so the plug-in classification MI estimator still
    applies (mirrors the Layer 60 ``score_candidates_by_cmi`` contract).

    Content-memoised wrapper: y is a fit-constant coerced by several independent gates per fit, each paying a full-n ``np.unique`` sort / quantile bin. The
    content-signature hash is ~20x cheaper than the sort; a COPY of the cached result is returned so a mutating caller cannot poison the cache. Bounded FIFO."""
    y_arr = np.asarray(y)
    _key = None
    try:
        _key = (y_arr.shape, str(y_arr.dtype), hash(y_arr.tobytes()))
    except Exception as e:
        logger.warning("y-coerce memo key computation failed, skipping the memo: %s", e)
        _key = None
    with _FE_GATE_MEMO_LOCK:
        if _key is not None:
            _hit = _COERCE_Y_MEMO.get(_key)
            if _hit is not None:
                return np.asarray(_hit.copy())
        _res = _coerce_y_classes_impl(y_arr)
        if _key is not None:
            if len(_COERCE_Y_MEMO) > 8:
                # evict-ok: memo; a miss recomputes the value
                _COERCE_Y_MEMO.pop(next(iter(_COERCE_Y_MEMO)))
            _COERCE_Y_MEMO[_key] = _res.copy()
    return _res


def _coerce_y_classes_impl(y_arr: np.ndarray) -> np.ndarray:
    """Uncached coercion body for ``_coerce_y_classes``: integer/bool y is factorised to dense 0..k-1 codes, low-cardinality float y (<=FEW_CLASSES_MAX uniques) is
    treated as already-categorical, and genuinely continuous float y is quantile-binned into 10 bins so the plug-in classification MI estimator applies."""
    if np.issubdtype(y_arr.dtype, np.integer) or y_arr.dtype == bool:
        _, y_bin = np.unique(y_arr.astype(np.int64), return_inverse=True)
        return y_bin.astype(np.int64)
    if np.issubdtype(y_arr.dtype, np.floating):
        finite = y_arr[np.isfinite(y_arr)]
        if not (finite.size and _has_more_distinct_than(finite, FEW_CLASSES_MAX)):
            _, y_bin = np.unique(y_arr, return_inverse=True)
            return cast("np.ndarray", y_bin.astype(np.int64))
        # Continuous: 10-bin quantile discretisation.
        from ._mi_greedy_cmi_fe import _quantile_bin

        return _quantile_bin(y_arr, nbins=10, host_only=True)
    # bench-attempt-rejected (2026-06-11, wave-2 W8 "extreme-imbalance / tiny-n target-binning guard"): hypothesis was that equi-frequency TARGET binning silently
    # yields a single-class degenerate bin under rare<<1% / n<200 y, corrupting MI -> unstable rare-feature ranking, and that a merge-degenerate-bins + coarser-nbins
    # fallback would stabilise it. FALSIFIED:
    #   * Classification rare-1% (n=150, ~1.5 positives): y is integer -> the factorize branch above,
    #     never _quantile_bin, so a degenerate target bin CANNOT form on the classification path.
    #   * Regression continuous y: _quantile_bin already drops duplicate quantile edges via
    #     np.unique(edges) (see _mi_greedy_cmi_fe._quantile_bin docstring + ``edges.size <= 2``
    #     branch) so collapse to <nbins bins is EXPLICIT and documented, not silent; tied-value bins
    #     produce finite, sane, stable plug-in MI (verified). Existing collapse guards already live at
    #     _adaptive_nbins.py:534 / _discretization_edges.py:259 / info_theory/_entropy_kernels.py:67.
    #   * The proposed cap-to-nbins / merge fix did NOT stabilise the rare-feature rank across 12
    #     seeds at n=150/1% (mean rank 5.25->5.33, std 1.96->2.36 - no gain, marginally worse). The
    #     rank instability is intrinsic small-n statistics (rare signal vs noise-MI chance at ~1.5
    #     positives), NOT a binning artefact; it is the cross-project "rare imbalance needs large-n"
    #     fact and no target-binning trick rescues it. Distinct from (and confirms) rejected idea #18
    #     (imbalance-MI rescore). Large-n balanced is byte-identical to the cap variant either way.
    # Do not re-attempt a degenerate-target-bin merge / coarser-nbins guard here.
    _, y_bin = np.unique(y_arr, return_inverse=True)
    return cast("np.ndarray", y_bin.astype(np.int64))


# bench-attempt-rejected (2026-06-11, / frontier-idea-3 "leave-candidate-out noise floor"): the hypothesis was that ``median(pool) + 3.5*1.4826*MAD(pool)``
# self-gates a LONE strong signal (signal pooled into med/MAD lifts the floor above itself), fixable by computing med/MAD leave-candidate-out or upper-trimmed.
# FALSIFIED by 300k-draw Monte Carlo:
#   * median/MAD is already robust to a single outlier, so the self-gating bug fires in only
#     ~10% of signal pools and there it is driven by WIDE NOISE spread, not signal self-pooling.
#   * upper-trim (cap 10%) fixed 50.2% of bug cases; true per-candidate LOO only 39.6%.
#   * BOTH catastrophically REGRESS the all-noise case: removing the top / held-out value lowers
#     the median while barely moving MAD, so the floor drops below the remaining noise band ->
#     all-noise leak rose classic 13575 -> trim 36741 / LOO 29619 (~2-3x more noise admitted).
# Net: attacks the wrong term and admits noise. Keep the pooled median+MAD floor as-is. Do not re-attempt LOO/trim on the noise floor; a real fix for the rare
# wide-noise miss would target the SIGMA threshold or an absolute-MI anchor, not the pooling of the candidate.


_RAW_MI_FLOOR_MEMO: dict[tuple, float] = {}


def _buffer_hash(a: np.ndarray) -> int:
    """Content hash of an array's buffer (with dtype and shape), without a ``tobytes()`` copy."""
    c = np.ascontiguousarray(a)
    try:
        import xxhash

        return int(xxhash.xxh3_64_intdigest(c.view(np.uint8).data)) ^ hash((c.dtype.str, c.shape))
    except ImportError:
        import hashlib

        return int.from_bytes(hashlib.blake2b(c.view(np.uint8).data, digest_size=8).digest(), "little") ^ hash((c.dtype.str, c.shape))


# Upper-tail level of the independence null used for the analytic floor.
_NULL_FLOOR_ALPHA = 1e-3


def _null_mi_floor(n_rows: int, nbins: int, n_y_classes: int) -> float:
    """Plug-in MI (nats) that a column independent of ``y`` exceeds with probability ``_NULL_FLOOR_ALPHA``: ``2 n MI`` is asymptotically chi-squared with
    ``(nbins - 1) * (n_y_classes - 1)`` degrees of freedom. Uses the nominal (largest) bin count, so the floor errs high rather than low."""
    df = max(1, (int(nbins) - 1) * (int(n_y_classes) - 1))
    if n_rows <= 0:
        return 0.0
    from scipy.stats import chi2

    return float(chi2.isf(_NULL_FLOOR_ALPHA, df)) / (2.0 * float(n_rows))


def _floor_from_raw_mi(raw_mi: np.ndarray, n_rows: int, nbins: int, y_bin: np.ndarray, mad_mult: float) -> float:
    """The noise floor from the raw columns' marginal MIs: ``median + mad_mult * 1.4826 * MAD``, bounded above by the strongest raw MI and below by the analytic independence quantile."""
    raw_mi = np.asarray(raw_mi, dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    raw_mi = raw_mi[np.isfinite(raw_mi)]
    if raw_mi.size == 0:
        return 0.0
    _null_floor = _null_mi_floor(int(n_rows), int(nbins), count_distinct_int(y_bin))
    med = float(np.median(raw_mi))
    mad = float(np.median(np.abs(raw_mi - med)))
    # MAD scaled to a std-equivalent (1.4826) so ``mad_mult`` reads like a sigma multiplier on a roughly-normal raw-MI distribution.
    _est = med + float(mad_mult) * 1.4826 * mad
    # Median + MAD of a handful of columns is erratic (on four raw columns it landed above the strongest one; with one more noise column it dropped
    # 15x), so it is bounded on both sides: never above the strongest raw column's MI (a "noise floor" over every real column is outside the scale
    # it was calibrated on), and never below the analytic independence quantile (a floor under the noise level is not a floor).
    return max(min(_est, float(raw_mi.max())), _null_floor)


def _column_is_numeric(frame, col) -> bool:
    """Numeric test for one column of a pandas or polars frame (the floor reads raw columns one at a time)."""
    if is_polars(frame):
        return bool(frame[col].dtype.is_numeric())
    return fe_column_is_numeric(frame, col)


def _column_values(frame, col, dtype) -> np.ndarray:
    """One column of a pandas or polars frame as a numpy array of ``dtype`` (a single-column copy, never the frame)."""
    return np.asarray(fe_column_values(frame, col), dtype=dtype)


def _numeric_rows(raw_X: Any, num_cols: Sequence[str]) -> np.ndarray:
    """``(k, n)`` matrix whose row ``i`` is column ``num_cols[i]`` at the fit's float dtype: the rows ``raw_mi_noise_floor`` hashes for its memo key and scores.

    The pandas columns of a frame built from a C-ordered ``(n, p)`` array are strided views; they are copied in row tiles (``gather_columns_to_rows``), which
    reads neighbouring columns together (13 of the 14 calls of a 100000 x 100 fit are memo hits that only build this matrix: 0.15 -> 0.03 s each)."""
    from ._numba_utils_shared import gather_columns_to_rows
    from ._numba_utils_typed_containers import append_array, new_f32_a_list, new_f64_a_list

    dt = _crit_np_dtype()
    rows = np.empty((len(num_cols), len(raw_X)), dtype=dt)
    views = [_column_values(raw_X, _c, dt) for _c in num_cols]
    if not views:
        return rows
    typed = new_f32_a_list() if np.dtype(dt) == np.float32 else new_f64_a_list()
    for v in views:
        append_array(typed, v)
    gather_columns_to_rows(typed, rows)
    return rows


def _row_sample_of_columns(raw_X: Any, num_cols: list, step: int, dtype: Any) -> np.ndarray:
    """``(k, rows)``: every ``step``-th row of each column of ``num_cols`` at ``dtype``. Columns that are views of one C-ordered ``(n, p)`` matrix (a frame built from an array) are read as one strided row
    slice of that matrix, where a strided slice of each column touched a cache line an element (0.27 s for 1000 columns of 100000 rows, seven times a fit); the values are those of the per-column slices.
    """
    from ._fast_host_ops import _column_in_matrix

    raws = [np.asarray(fe_column_values(raw_X, c)) for c in num_cols]
    homes = [_column_in_matrix(r) for r in raws]
    found = [h for h in homes if h is not None]
    if homes and len(found) == len(homes) and all(h[0] is found[0][0] for h in found):
        sub = found[0][0][::step]
        return np.ascontiguousarray(sub[:, np.asarray([h[1] for h in found], dtype=np.intp)].T, dtype=dtype)
    # bench-attempt-rejected (2026-12-14): one gather of the strided rows of a pandas frame's (K, n) block in place of the stacked slices, 0.076 against 0.080 s at 1000 x 100000 with step 4: a
    # strided read touches every cache line of the block either way, so the read of the block is the cost
    return np.asarray(np.stack([r[::step] for r in raws]), dtype=dtype)


#: ``id(frame) -> (weakref to the frame, column names, rows, dtype, sample hash)``: the row-sample hash of :func:`_blocked_floor_key`, computed once per frame and column list while a selector fit runs
#: (the raw frame does not change inside a fit; four to eight gates of one fit ask for the floor, and each sample read 1000 columns at 25 ms quiet, 200 ms beside the concurrent stages at 100000 x 1000).
#: Cleared at fit end (``_fit_scoped_release``); outside a fit the hash is computed on every call, so a frame edited in place between direct calls is never keyed by its old content.
_BLOCKED_SAMPLE_HASH: dict[int, tuple] = {}
_BLOCKED_SAMPLE_HASH_LOCK = threading.Lock()


def clear_blocked_sample_hashes() -> None:
    """Forget the per-fit row-sample hashes of the raw frames (fit-end release)."""
    with _BLOCKED_SAMPLE_HASH_LOCK:
        _BLOCKED_SAMPLE_HASH.clear()


def _fit_active() -> bool:
    """Whether a selector fit is in flight (its raw frame is then fit-constant)."""
    import sys

    helpers = sys.modules.get("mlframe.feature_selection.filters.mrmr._mrmr_class_fit_helpers")
    return helpers is not None and int(getattr(helpers, "_ACTIVE_FIT_COUNT", 0)) > 0


def _row_sample_hash(raw_X: Any, num_cols: list) -> int:
    """Hash of every ``len // 2048``-th row of the columns ``num_cols`` at the crit dtype; within a fit, computed once per frame and column list."""
    import weakref

    dtype = _crit_np_dtype()
    cols = tuple(num_cols)
    _step = max(1, len(raw_X) // 2048)
    if not _fit_active():
        return _buffer_hash(np.ascontiguousarray(_row_sample_of_columns(raw_X, num_cols, _step, dtype)))
    try:
        ref = weakref.ref(raw_X)
    except TypeError as exc:  # a frame type without weak references: nothing is cached
        logger.debug("row-sample hash not remembered for a %s frame (%s)", type(raw_X).__name__, exc)
        return _buffer_hash(np.ascontiguousarray(_row_sample_of_columns(raw_X, num_cols, _step, dtype)))
    # held across the read, the hash and the write: concurrent gates of one fit wait for the first one's hash instead of reading the same sample again
    with _BLOCKED_SAMPLE_HASH_LOCK:
        ent = _BLOCKED_SAMPLE_HASH.get(id(raw_X))
        if ent is not None and ent[0]() is raw_X and ent[1] == cols and ent[2] == len(raw_X) and ent[3] == np.dtype(dtype):
            return int(ent[4])
        h = _buffer_hash(np.ascontiguousarray(_row_sample_of_columns(raw_X, num_cols, _step, dtype)))
        _BLOCKED_SAMPLE_HASH[id(raw_X)] = (ref, cols, len(raw_X), np.dtype(dtype), h)
        return h


def _blocked_floor_key(raw_X: Any, num_cols: list, y_bin: np.ndarray, nbins: int, mad_mult: float) -> "tuple | None":
    """Memo key of the blocked raw-MI floor: a hash of an even sample of the rows of every column (the whole matrix is never held), ``None`` when it cannot be computed."""
    try:
        return ("blocked", tuple(num_cols), len(raw_X), _row_sample_hash(raw_X, num_cols), _buffer_hash(y_bin), int(nbins), float(mad_mult))
    except Exception as e:
        logger.warning("blocked raw-MI-floor memo key computation failed, skipping the memo: %s", e)
        return None


def raw_mi_noise_floor(
    raw_X: pd.DataFrame,
    y: np.ndarray | pd.Series,
    *,
    nbins: int = 10,
    mad_mult: float = 3.5,
    columns: Optional[Sequence[str]] = None,
) -> float:
    """Noise floor = ``median(raw_mi) + mad_mult * MAD(raw_mi)`` over the numeric raw columns' marginal ``MI(col; y)``.

    Anchoring on the RAW distribution (not the engineered pool) is the Layer 90
    lesson: an engineered-pool floor drifts with the pool, so a pool of
    uniformly weak engineered columns sets its own low bar and lets noise through. The raw distribution is a stable reference for "what an uninformative-to-weak
    column's MI looks like on this y at this n".

    Returns 0.0 when there are no usable numeric raw columns (degenerate: the caller then keeps everything that clears 0, i.e. any column with MI > 0).

    Content-memoised (same pattern as ``_coerce_y_classes``): ``raw_X``/``y`` are fit-constant and several independent FE gates call this within one fit, each
    paying the full ``_mi_classif_batch`` scan over the raw numeric columns. Keyed on a cheap content hash instead of the recompute; bounded FIFO. Unlike
    ``_coerce_y_classes`` the return value is an immutable float, so no defensive copy.
    """
    from ._orthogonal_univariate_fe import _mi_classif_batch

    if not (is_pandas(raw_X) or is_polars(raw_X)) or raw_X.shape[1] == 0:
        return 0.0
    _candidates = raw_X.columns if columns is None else [c for c in columns if c in raw_X.columns]
    num_cols = [c for c in _candidates if _column_is_numeric(raw_X, c)]
    if not num_cols:
        return 0.0
    y_bin = _coerce_y_classes(y)
    from ._binned_numeric_agg_batches import column_blocks

    blocks = column_blocks(num_cols, len(raw_X))
    if len(blocks) > 1:
        # The raw matrix does not fit the free memory in one piece: the MI of a column does not depend on the others, so the vector is scored block by block.
        # Each block's MI is taken exactly as the whole-matrix call returns it (no cast here): a cast to the crit dtype
        # rounds the blocks differently from the whole matrix, and the floor moves in the last digits.
        # The memo key of this branch is a hash of an even sample of the rows of every column (the whole matrix is never held): four gates ask for this floor within one fit, and each scan of 1000 columns x 500000 rows took
        # a minute of host scoring. The raw columns and ``y`` do not change inside a fit; the lock stays held while the first caller computes, so concurrent callers wait for the value instead of repeating the scan.
        _blocked_key = _blocked_floor_key(raw_X, num_cols, y_bin, nbins, mad_mult)
        with _FE_GATE_MEMO_LOCK:
            if _blocked_key is not None:
                _blocked_hit = _RAW_MI_FLOOR_MEMO.get(_blocked_key)
                if _blocked_hit is not None:
                    return _blocked_hit
            from ._fe_frame_device_store import mi_block

            blocked_mi = np.concatenate(
                [
                    _mi_classif_batch(
                        mi_block(raw_X, block, _crit_np_dtype()) if is_pandas(raw_X) else stack_columns([_column_values(raw_X, c, _crit_np_dtype()) for c in block]), y_bin, nbins=nbins
                    )
                    for block in blocks
                ]
            )
            _blocked_floor = _floor_from_raw_mi(blocked_mi, len(raw_X), nbins, y_bin, mad_mult)
            if _blocked_key is not None:
                if len(_RAW_MI_FLOOR_MEMO) > 8:
                    # evict-ok: memo; a miss recomputes the value
                    _RAW_MI_FLOOR_MEMO.pop(next(iter(_RAW_MI_FLOOR_MEMO)))
                _RAW_MI_FLOOR_MEMO[_blocked_key] = _blocked_floor
            return _blocked_floor
    # Stack column by column: raw_X[num_cols] would copy a sub-frame before the float64 matrix copy the scorer needs.
    # The columns are collected as contiguous rows and hashed in that layout; the (n, k) matrix the scorer needs is built (by tiles) only on a memo miss, since stacking it column by column
    # writes with a stride of k items (0.28 s per call at 100000 x 100).
    rows = _numeric_rows(raw_X, num_cols)

    _key = None
    try:
        # Hash the buffers directly; tobytes() would copy the whole matrix just to key the memo.
        _key = (tuple(num_cols), (rows.shape[1], rows.shape[0]), _buffer_hash(rows), _buffer_hash(y_bin), int(nbins), float(mad_mult))
    except Exception as e:
        logger.warning("raw-MI-floor memo key computation failed, skipping the memo: %s", e)
        _key = None

    with _FE_GATE_MEMO_LOCK:
        if _key is not None:
            _hit = _RAW_MI_FLOOR_MEMO.get(_key)
            if _hit is not None:
                return _hit
        # Class-B :311 collapse: under STRICT-residency ``_mi_classif_batch(arr)`` already routes through the resident plug-in but re-uploads this FIT-CONSTANT raw matrix
        # fresh at _orth_mi_backends:311. The matrix is the raw numeric columns verbatim (a pure baseline, re-scored across the fit), so route it through the
        # resident-operand cache -> uploaded ONCE. Same percentile-edge resident estimator the host STRICT path uses -> byte-identical per-column MI -> byte-identical
        # median+MAD floor. None on any cupy failure / non-strict -> the EXACT host scorer below (byte-identical default path untouched).
        from ._numba_utils import rows_to_columns
        from ._fe_frame_device_store import register_matrix
        from ._resident_raw_mi import resident_raw_baseline_mi

        arr = rows_to_columns(rows)
        if is_pandas(raw_X):
            register_matrix(arr, raw_X, list(num_cols))  # the frame store serves the baseline's device block when it holds these columns
        raw_mi = resident_raw_baseline_mi(arr, y_bin, ("raw_noise_floor", tuple(num_cols)), nbins=nbins)
        if raw_mi is None:
            raw_mi = _mi_classif_batch(arr, y_bin, nbins=nbins)
        _res = _floor_from_raw_mi(raw_mi, int(arr.shape[0]), nbins, y_bin, mad_mult)

        if _key is not None:
            if len(_RAW_MI_FLOOR_MEMO) > 8:
                # evict-ok: memo; a miss recomputes the value
                _RAW_MI_FLOOR_MEMO.pop(next(iter(_RAW_MI_FLOOR_MEMO)))
            _RAW_MI_FLOOR_MEMO[_key] = _res
    return _res


_LOCAL_GATE_NULL_PERMUTATIONS = 39


_PERMUTATION_MEMO: "dict[int, list[np.ndarray]]" = {}
_PERMUTATION_MEMO_LOCK = threading.Lock()
_PERMUTATION_MEMO_MAX = 4


def local_gate_permutations(n_rows: int) -> "list[np.ndarray]":
    """The row permutations of the local gate's family-wise null (fixed seed, so every candidate batch of one family is scored against the same permutations).

    The permutations depend on ``n_rows`` alone and every family's gate asks for them again (39 permutations of 100000 rows are about 60 ms of generator work per call, 29 thread-seconds
    in a 1000-column fit), so they are generated once per row count and shared read-only."""
    key = int(n_rows)
    with _PERMUTATION_MEMO_LOCK:
        cached = _PERMUTATION_MEMO.get(key)
    if cached is not None:
        return list(cached)
    rng = np.random.default_rng(0)
    perms = [rng.permutation(key) for _ in range(_LOCAL_GATE_NULL_PERMUTATIONS)]
    for p in perms:
        p.setflags(write=False)
    with _PERMUTATION_MEMO_LOCK:
        if len(_PERMUTATION_MEMO) >= _PERMUTATION_MEMO_MAX:
            _PERMUTATION_MEMO.pop(next(iter(_PERMUTATION_MEMO)))  # evict-ok: memo; a miss regenerates the same permutations
        _PERMUTATION_MEMO.setdefault(key, perms)
    return list(perms)


def select_above_floor(cand_cols: Sequence[str], cand_mi: np.ndarray, floor: float, reject_sink: Optional[Callable[..., None]], top_k: Optional[int]) -> list[str]:
    """The columns whose MI clears ``floor``, by descending MI, at most ``top_k`` of them (no cap when ``top_k`` is None / <= 0); every column that does not clear it goes to ``reject_sink``."""
    scored = [(col, float(cand_mi[j])) for j, col in enumerate(cand_cols) if np.isfinite(cand_mi[j]) and cand_mi[j] >= floor]
    # W6 (class-closure): record every candidate the shared abs-MAD noise floor kills (raw_mi_noise_floor = med+k*MAD). Pure-record; the kept set is computed
    # independently above so selection is byte-identical.
    if reject_sink is not None:
        for j, col in enumerate(cand_cols):
            _mi = cand_mi[j]
            if not np.isfinite(_mi) or _mi < floor:
                try:
                    reject_sink(
                        gate="marginal_uplift_floor",
                        candidate=str(col),
                        operands=None,
                        operator="unified_local_mi_gate",
                        observed=float(_mi),
                        threshold=float(floor),
                        reason=(
                            "unified local-MI abs-MAD floor: MI below med+k*MAD raw noise floor"
                            if np.isfinite(_mi)
                            else "unified local-MI gate: MI could not be computed (non-finite), candidate dropped"
                        ),
                    )
                except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
                    logger.debug("suppressed: %s", e)
                    pass
    scored.sort(key=lambda t: t[1], reverse=True)
    if top_k is not None and int(top_k) > 0:
        scored = scored[: int(top_k)]
    return [col for col, _mi in scored]


def local_mi_gate(
    enc_df: pd.DataFrame,
    y: np.ndarray | pd.Series,
    raw_X: Optional[pd.DataFrame] = None,
    *,
    top_k: Optional[int] = None,
    nbins: int = 10,
    mad_mult: float = 3.5,
    floor: Optional[float] = None,
    reject_sink: Optional[Callable[..., None]] = None,
    raw_columns: Optional[Sequence[str]] = None,
) -> list[str]:
    """Tier-1 local MI floor. Returns the subset of ``enc_df`` columns to keep.

    ``raw_columns`` restricts the floor's reference to those columns of ``raw_X`` without the caller building a sub-frame.

    A column is kept when ``MI(col; y) >= floor`` where ``floor`` is the ``raw_mi_noise_floor`` of ``raw_X`` (or the explicit ``floor`` argument). Survivors are
    then ranked by MI and the top-``top_k`` retained (no cap when ``top_k`` is None / <= 0). Column order in the returned list follows descending MI.

    Non-numeric engineered columns (should not occur - every emitter produces numeric output) are dropped defensively.
    """
    from ._orthogonal_univariate_fe import _mi_classif_batch

    if not isinstance(enc_df, pd.DataFrame) or enc_df.shape[1] == 0:
        return []
    cand_cols = [c for c in enc_df.columns if pd.api.types.is_numeric_dtype(enc_df[c])]
    if not cand_cols:
        return []
    if floor is None:
        floor = raw_mi_noise_floor(raw_X, y, nbins=nbins, mad_mult=mad_mult, columns=raw_columns) if raw_X is not None else 0.0
    y_bin = _coerce_y_classes(y)
    from ._binned_numeric_agg_batches import StreamingLocalGate, column_blocks

    blocks = column_blocks(cand_cols, len(enc_df))
    if len(blocks) > 1:
        # The candidate matrix does not fit the free memory in one piece: score it block by block. The observed MI of a column does not depend on the others and the family null is the maximum
        # of the blocks' maxima under the same permutations, so the survivors are those of one pass.
        gate = StreamingLocalGate(y, None, reject_sink, nbins=nbins, floor0=float(floor), top_k=top_k, keep_columns=False)
        for block in blocks:
            gate.score_batch(enc_df[block])
        return gate.finalize()[0]
    arr = enc_df[cand_cols].to_numpy(dtype=_crit_np_dtype())
    # NOTE (device-born gate): unlike the CONDITIONAL gate (whose tau-grid candidates are derived from a few RESIDENT operand columns and so can be built device-born,
    # collapsing the host matrix upload), ``local_mi_gate``'s candidates ARE the engineered ``enc_df`` block - arbitrary per-call columns with no cacheable operand
    # basis. Its single ``cp.asarray`` upload under the STRICT resident ``_mi_classif_batch`` is therefore irreducible (the matrix must reach the device once).
    # Routing it through a separate resident wrapper only RELOCATES the same one-shot upload without collapsing it, so this path stays on the exact host
    # ``_mi_classif_batch`` (byte-identical; the STRICT branch inside already uploads once + caches y).
    # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    from ._hermite_fe_mi import column_mi_memo_disabled

    with column_mi_memo_disabled():  # a family's candidates are new columns: no memo hit, only the fingerprint pass
        # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        cand_mi = np.asarray(_mi_classif_batch(arr, y_bin, nbins=nbins), dtype=np.float64)
    # Family-wise calibration: the raw-column floor says nothing about the null of the MAXIMUM over this candidate set (engineered and
    # aggregated candidates have their own spread; a grouped-aggregate of an id-like column cleared the raw floor under STRICT). The
    # floor is therefore raised to the 95th percentile of the per-permutation maximum MI over the same candidates. The candidates are
    # binned without the target, so permuting y only breaks the candidate-target pairing, which is what the null needs.
    if arr.shape[1] >= 2 and len(y_bin) > 0:
        from ._orthogonal_univariate_fe._orth_mi_null_max import null_max_mi

        _perms = local_gate_permutations(len(y_bin))
        # The candidate matrix is binned once for all permutations (bit-identical to scoring it once per permutation).
        _null_max = null_max_mi(arr, np.asarray(y_bin), _perms, nbins, _mi_classif_batch)
        floor = max(float(floor), float(np.quantile(_null_max, 0.95)))
    return select_above_floor(cand_cols, cand_mi, floor, reject_sink, top_k)


# ---------------------------------------------------------------------------
# Tier 2: unified second-pass CMI gate (cross-mechanism)
# ---------------------------------------------------------------------------


def unified_second_pass_gate(
    X_with_all_engineered: pd.DataFrame,
    y: np.ndarray | pd.Series,
    raw_cols: Sequence[str],
    engineered_cols: Sequence[str],
    *,
    max_keep: Optional[int] = None,
    min_cmi_gain: float = 0.005,
    nbins: int = 10,
    seed_raw_cols_count: int = 4,
) -> list[str]:
    """Tier-2 unified second-pass CMI gate over ALL engineered columns.

    Greedily seats engineered columns by ``CMI(col; y | running_support)``.
    The running support is seeded with the top-``seed_raw_cols_count`` RAW numeric columns by marginal MI (the "raw signal" the engineered pool must beat), then
    grows by each seated engineered winner. A column is dropped when its best CMI over the current support is ``< min_cmi_gain`` - it adds no new information beyond
    raw + already-seated engineered columns.

    This catches CROSS-mechanism redundancy: ``count(cat_a)`` and ``freq(cat_a)`` have identical equi-frequency bin patterns, so once one is seated the other's CMI
    collapses to ~0 and it is dropped, even though each mechanism's own local gate would keep both.

    Bin-pattern dedup: a candidate whose quantile-bin fingerprint matches an already-seated winner is skipped outright (its CMI is identically zero given the seated
    column, but the explicit skip avoids float ties admitting it).

    Parameters
    ----------
    X_with_all_engineered : DataFrame
        Frame containing both the raw and the engineered columns.
    y : array-like
    raw_cols : sequence of str
        Raw (non-engineered) column names; the conditioning seed is drawn from their numeric subset.
    engineered_cols : sequence of str
        Engineered column names to gate. Only these are eligible to be kept.
    max_keep : int or None
        Hard cap on the number of engineered columns kept. None = no cap (greedy still stops when no candidate clears ``min_cmi_gain``).
    min_cmi_gain : float
        Minimum CMI a candidate must add over the current support to be seated.
    nbins : int
        Equi-frequency bins per column.
    seed_raw_cols_count : int
        Number of top-marginal-MI raw numeric columns folded into the initial conditioning support. 0 = start with empty support (pure marginal MI ranking at the first
        step).

    Returns
    -------
    list[str]
        Engineered column names to KEEP, in selection order.
    """
    from ._mi_greedy_cmi_fe import _cmi_from_binned, _quantile_bin, _renumber_joint
    from ._orthogonal_univariate_fe import _mi_classif_batch

    if not isinstance(X_with_all_engineered, pd.DataFrame):
        raise TypeError("unified_second_pass_gate: X must be a pandas DataFrame; got " f"{type(X_with_all_engineered).__name__}")
    eng = [c for c in engineered_cols if c in X_with_all_engineered.columns and pd.api.types.is_numeric_dtype(X_with_all_engineered[c])]
    if not eng:
        return []
    y_bin = _coerce_y_classes(y)

    # Seed the conditioning support with the top-N raw numeric columns by marginal MI - the "raw signal" the engineered pool must add to.
    raw_num = [c for c in raw_cols if c in X_with_all_engineered.columns and pd.api.types.is_numeric_dtype(X_with_all_engineered[c])]
    z_joint: Optional[np.ndarray] = None
    frag_cap = max(2, int(y_bin.size) // 5)
    if raw_num and int(seed_raw_cols_count) > 0:
        raw_arr = X_with_all_engineered[raw_num].to_numpy(dtype=_crit_np_dtype())
        # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
        raw_mi = np.asarray(_mi_classif_batch(raw_arr, y_bin, nbins=nbins), dtype=np.float64)
        order = np.argsort(-raw_mi, kind="stable")  # plug-in MI is quantised, so ties are real: break them by position, reproducibly
        seed_cols = [raw_num[i] for i in order[: int(seed_raw_cols_count)]]
        seed_bins = [_quantile_bin(X_with_all_engineered[c].to_numpy(), nbins=nbins) for c in seed_cols]
        for seed_bin in seed_bins:
            # the seed obeys the same fragmentation cap as the seated winners: a joint of several raw columns that is near-unique per row would zero every later CMI
            if z_joint is None:
                z_joint, _ = _renumber_joint(seed_bin)
                continue
            candidate_joint, _ = _renumber_joint(z_joint, seed_bin)
            if int(np.unique(candidate_joint).size) <= frag_cap:
                z_joint = candidate_joint

    # Pre-bin every engineered candidate + fingerprint for monotone-equivalence dedup against seated winners.
    cand_bins: dict[str, np.ndarray] = {c: _quantile_bin(X_with_all_engineered[c].to_numpy(), nbins=nbins) for c in eng}
    cand_fp: dict[str, bytes] = {c: cand_bins[c].tobytes() for c in eng}

    winners: list[str] = []
    winner_fps: set[bytes] = set()
    remaining = set(eng)
    cap = int(max_keep) if (max_keep is not None and int(max_keep) > 0) else len(eng)

    while remaining and len(winners) < cap:
        best_name = None
        best_cmi = -1.0
        for name in eng:  # candidate order, not set order: equal-CMI candidates must resolve the same way in every process
            if name not in remaining or cand_fp[name] in winner_fps:
                continue
            cmi = _cmi_from_binned(cand_bins[name], y_bin, z_joint)
            if cmi > best_cmi:
                best_cmi = cmi
                best_name = name
        if best_name is None or best_cmi < float(min_cmi_gain):
            break
        winners.append(best_name)
        winner_fps.add(cand_fp[best_name])
        remaining.discard(best_name)
        # Fold the winner into Z (under the fragmentation cap) so the next CMI measures the gain ON TOP OF this column - this is what drops the cross-mechanism redundant
        # siblings.
        new_bin = cand_bins[best_name]
        if z_joint is None or z_joint.size == 0:
            z_joint = new_bin.copy()
        else:
            candidate_joint, _ = _renumber_joint(z_joint, new_bin)
            if int(np.unique(candidate_joint).size) <= frag_cap:
                z_joint = candidate_joint
            # else: freeze Z so later candidates stay measurable.

    return winners
