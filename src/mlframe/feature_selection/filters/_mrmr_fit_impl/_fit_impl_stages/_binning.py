"""Discretisation stages of ``_fit_impl``: target re-binning and compact code storage."""

from __future__ import annotations

import threading

# --- imports (managed) ---
import hashlib
import logging

import numpy as np
from mlframe._finite import all_finite
from mlframe.feature_selection.filters.discretization.shared import code_alloc_dtype as _code_alloc_dtype
from mlframe._array_buffer import array_buffer
from mlframe._numba_parallel_guard import concurrent_entry_ok
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
import os
from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_core import logger
from typing import Optional, Any

from mlframe.feature_selection.filters._binning_spec import BinningSpec, spec_from_estimator
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
from mlframe.utils.log_throttle import log_throttle

# --- end imports ---

_HONEST_NULL_MEMO_BYTES = 128 * 1024 * 1024  # budget of the per-fit memo of re-binned codes under permuted targets


def _validated_target_classes(y: np.ndarray, max_y_classes: int = 64, y_pseudo_classes: int = 16) -> "np.ndarray | None":
    """The target as ``mdlp_bin_edges_oos_validated`` sees it: unchanged with at most ``max_y_classes`` distinct values, otherwise the index of its
    quantile class among ``min(max_y_classes, y_pseudo_classes)`` classes. ``None`` when the target has non-finite values (the production path drops those rows; the null is then left to the
    categorise-per-permutation path)."""
    y = np.asarray(y)
    if y.dtype.kind in "OUS":
        return y if np.unique(y).size <= max_y_classes else None
    if y.dtype.kind == "f" and not all_finite(y):
        return None
    if np.unique(y).size <= max_y_classes:
        return y
    edges = np.unique(np.quantile(y, np.linspace(0.0, 1.0, max(2, min(int(max_y_classes), int(y_pseudo_classes))) + 1)[1:-1]))
    return np.searchsorted(edges, y, side="right")


def _fold_support(self) -> "int | None":
    """The ``min_support`` handed to ``categorize_dataset``: the configured one under ``categorical_fold_strategy="min_support"``, else ``None`` (the frequency cap alone)."""
    if getattr(self, "categorical_fold_strategy", "frequency") != "min_support":
        return None
    return int(getattr(self, "categorical_fold_min_support", 5))


def _fold_target(self, y: Any) -> "np.ndarray | None":
    """Class codes of the target ``y`` for ``categorical_fold_strategy="target_stat"`` (``None`` under any other strategy, for a missing target or one with fewer than two classes)."""
    if getattr(self, "categorical_fold_strategy", "frequency") != "target_stat" or y is None:
        return None
    from mlframe.feature_selection.filters.discretization.shared import target_classes

    return target_classes(np.asarray(y))


def _target_dependent_columns(x, cols, *, include_categorical: bool = False) -> "set[str] | None":
    """Names among ``cols`` whose supervised codes can change when the target is permuted.

    Those are the numeric columns with more distinct finite values than the low-cardinality cap of the supervised binner. Every other column (categorical, or numeric with few
    values) is binned without the target, so its observed codes are also its codes under any permutation of the target. ``None`` when ``x`` is not a pandas frame (the caller then
    re-bins every column).
    """
    import pandas as pd

    from mlframe.feature_selection.filters._fe_frame_ops import fe_column_array, fe_column_dtype
    from mlframe.feature_selection.filters._honest_spec import _LOW_CARD_CAP

    if not isinstance(x, pd.DataFrame):
        return None
    # dtypes and values are read from the columns' backing arrays: ``x[c]`` built a Series per column, 20000 of them per call on a 10000-column frame
    present = [c for c in cols if c in x.columns]
    dtypes = [fe_column_dtype(x, c) for c in present]
    numeric = {str(c) for c, dt in zip(present, dtypes) if pd.api.types.is_numeric_dtype(dt) and _has_more_than_distinct(fe_column_array(x, c), _LOW_CARD_CAP)}
    if not include_categorical:
        return numeric
    # the target-aware categorical fold maps levels from the target, so those columns' codes change under a permuted target as well
    # a bool column counts as categorical here: pandas calls it numeric, but its two levels are folded by the target like any other level set
    return numeric | {str(c) for c, dt in zip(present, dtypes) if pd.api.types.is_bool_dtype(dt) or not pd.api.types.is_numeric_dtype(dt)}


_DISTINCT_PROBE_ROWS = 4096


def _n_distinct(col: Any) -> int:
    """``nunique(dropna=True)`` of a Series or of a column's backing array (a missing value, NaN or NaT, is not a value)."""
    if isinstance(col, np.ndarray):
        import pandas as pd

        u = pd.unique(col)
        return int(u.size - int(np.count_nonzero(pd.isna(u))))
    if hasattr(col, "nunique"):
        return int(col.nunique(dropna=True))
    import pandas as pd

    return int(pd.Series(col, copy=False).nunique(dropna=True))


def _has_more_than_distinct(col: Any, cap: int) -> bool:
    """``col.nunique(dropna=True) > cap`` of a Series or a column's backing array: a numeric array is scanned until its ``cap + 1``-th distinct value (``pd.unique`` of a 4096-row head was 0.4 ms a
    column, 4.2 s over a 10000-column frame); otherwise a head sample that already holds more distinct values than ``cap`` decides it (the sample's distinct values are among the column's), only a
    column that does not is counted in full."""
    if isinstance(col, np.ndarray):
        from mlframe.feature_selection.filters._fast_host_ops import more_distinct_than

        decided = more_distinct_than(col, cap)
        if decided is not None:
            return decided
    head = col.iloc[:_DISTINCT_PROBE_ROWS] if hasattr(col, "iloc") else col[:_DISTINCT_PROBE_ROWS]
    if head.shape[0] < col.shape[0] and _n_distinct(head) > cap:
        return True
    return bool(_n_distinct(col) > cap)


def _compact_code_storage(data):
    """Narrow the discretised code matrix to the smallest integer dtype its range fits (MLFRAME_MRMR_COMPACT_CODES=0 opts out)."""
    if data.size and os.environ.get("MLFRAME_MRMR_COMPACT_CODES", "1").strip().lower() not in ("0", "false", "off", "no"):
        try:
            _dmin = int(data.min())
            _dmax = int(data.max())
            from mlframe.feature_selection.filters.discretization.shared import narrowest_code_dtype

            _store_dt: Optional[type] = narrowest_code_dtype(_dmin, _dmax)  # int8 up to 127, uint8 for 0..255 (a 256-cardinality categorical), int16 above
            if _store_dt in (np.int32, np.int64):
                _store_dt = None
            if _store_dt is not None and data.dtype.itemsize > np.dtype(_store_dt).itemsize:
                data = data.astype(_store_dt, copy=False)
        except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
            logger.debug("mrmr: narrowing stored codes dtype failed: %r", e, exc_info=True)
            pass
    return data


def _rebin_continuous_targets(self, _binning, target_indices, cols, _x_for_cat, nbins, data, verbose):
    """Re-bin continuous target columns with the legacy equal-frequency quantile path so target codes keep their signal."""
    if _binning is not None and len(target_indices) > 0:
        from mlframe.feature_selection.filters.discretization import discretize_array as _t_discretize

        for _ti in target_indices:
            _t_name = cols[int(_ti)]
            try:
                _t_raw = np.asarray(_x_for_cat[_t_name].to_numpy() if hasattr(_x_for_cat[_t_name], "to_numpy") else _x_for_cat[_t_name])
            except Exception as e:  # nosec B112 - swallow converted to debug-log, non-fatal by design
                logger.debug("mrmr: extracting raw values for column %r during cat-handling failed: %r", _t_name, e, exc_info=True)
                continue
            if _t_raw.dtype.kind not in "fiub" or _t_raw.ndim != 1:
                continue
            _t_finite = _t_raw[np.isfinite(_t_raw.astype(_crit_np_dtype()))] if _t_raw.dtype.kind == "f" else _t_raw
            if np.unique(_t_finite).size <= int(self.quantization_nbins):
                continue  # discrete / classification target: keep its native classes
            if _t_raw.dtype.kind in "iub":
                from ._post_selection import _is_classification_target

                if _is_classification_target(self, _t_finite):
                    # a class target with more classes than quantile bins keeps one code per class: merging its classes into quantile bins lost what told them
                    # apart (24 classes of y = 6*a + 2*b + c folded into 10 bins: b's gain fell from 1.10 to 0.82 nats and c, worth 0.34, was never selected)
                    _cls_codes = np.unique(_t_raw, return_inverse=True)[1].reshape(-1)
                    _cls_nb = int(_cls_codes.max()) + 1
                    if int(nbins[int(_ti)]) != _cls_nb or not np.array_equal(data[:, int(_ti)], _cls_codes):
                        data[:, int(_ti)] = _cls_codes
                        nbins[int(_ti)] = _cls_nb
                    continue
            _t_codes = _t_discretize(
                arr=_t_raw.astype(_crit_np_dtype()),
                n_bins=int(self.quantization_nbins),
                method=str(self.quantization_method),
                dtype=self.quantization_dtype,
            )
            _t_nb = int(np.max(_t_codes)) + 1
            if _t_nb >= 2 and (int(nbins[int(_ti)]) != _t_nb or not np.array_equal(data[:, int(_ti)], _t_codes)):
                if verbose:
                    logger.info(
                        "MRMR.fit target-rebin guard: target %r re-binned from the adaptive "
                        "binning=%s encoding (%d bins, max-bin %.1f%%) to the legacy "
                        "%s/%d equal-frequency codes (%d bins) -- the adaptive strategy is "
                        "feature-side only; on the target it degrades MI sensitivity.",
                        _t_name,
                        _binning.describe(),
                        int(nbins[int(_ti)]),
                        100.0 * float(np.bincount(data[:, int(_ti)].astype(np.int64)).max()) / max(1, data.shape[0]),
                        str(self.quantization_method),
                        int(self.quantization_nbins),
                        _t_nb,
                    )
                data[:, int(_ti)] = _t_codes
                nbins[int(_ti)] = _t_nb


_WARMUPS: "dict[int, Any]" = {}
_WARMUPS_LOCK = threading.Lock()  # guards the table only (the dict operations), never the warm-up or the join


def _float32_columns(X: Any) -> int:
    """Number of float32 columns of the frame ``X``."""
    return int(sum(1 for dt in X.dtypes if dt == np.float32))


def _device_mdlp_takes_frame(spec: Any, X: Any, cache_dir: Any) -> bool:
    """Whether the real discretisation sends the frame's columns through the device MDLP route (``mdlp_edges_device``: MDLP edges, no edge cache directory, a float32 matrix, the swept device verdict
    for its cells), taken here as most of the frame's columns being float32. That route computes the edges and codes of a block in one device pass and does not consult the content-keyed edge memo,
    so a warm-up pass would categorise the raw frame a second time for nothing: at 100000 x 10000 the fit waited 9.7 s for it before redoing the work."""
    if spec.edge_method != "mdlp" or cache_dir is not None or len(X.columns) == 0:
        return False
    n_f32 = _float32_columns(X)
    if 2 * n_f32 < len(X.columns):
        return False
    from mlframe.feature_selection.filters.discretization import mdlp_edges_device_chosen

    return bool(mdlp_edges_device_chosen(len(X) * n_f32))


def start_discretization_warmup(self: Any, X: Any, y: Any) -> None:
    """Start the supervised edge search of the raw columns on a worker thread, while the feature-engineering cascades run.

    The edges of a column are a function of its values, the target and the settings only, and are memoised by content (``compute_col_edges``), so categorising the raw frame now fills the memo
    and the real categorisation after the cascades takes those columns from it (the codes are then the same ones: an edge hit returns the edges the search would). The pass reads a private copy of
    the frame; ``_discretize_inputs`` waits for it. Does nothing for an unsupervised strategy, a non-pandas frame, the legacy fill path or with the stage concurrency off.
    """
    import pandas as pd

    from mlframe.feature_selection.filters._mrmr_fit_impl._fe_stage_concurrency import concurrency_enabled

    spec = spec_from_estimator(self)
    if not concurrency_enabled() or not spec.supervised:
        return
    if not isinstance(X, pd.DataFrame) or self.nan_strategy in ("ffill_bfill",):
        return
    if _device_mdlp_takes_frame(spec, X, getattr(self, "cache_dir", None)):
        log_throttle(
            logger, "_binning.warmup_skipped_device_mdlp", logging.INFO,
            "discretisation warm-up skipped: the device MDLP route bins the %d float32 columns of this frame, and it does not read the edge memo the warm-up fills", int(_float32_columns(X)),
        )
        return
    if not concurrent_entry_ok():
        # The caller's thread runs its parallel kernels without the guard while the warm-up runs, so on this threading layer the two must not overlap.
        log_throttle(logger, "_binning.warmup_skipped_layer", logging.INFO, "discretisation warm-up skipped: numba's threading layer does not take two threads at once")
        return
    try:
        from mlframe.feature_selection.filters.mrmr.shared import target_to_numpy_values as _target_to_numpy_values

        kwargs = _strategy_kwargs(self, spec)
        vals = self._coerce_target_dtype(_target_to_numpy_values(y))
        y_for = np.asarray(vals[:, 0] if vals.ndim == 2 else vals)
        # Shallow: its own column index keeps the FE stages' new columns out of the warm-up's view, and the buffers stay shared, so no second copy of the data is taken.
        frame = X.copy(deep=False)
    except Exception as exc:
        log_throttle(logger, "_binning.warmup_skipped", logging.INFO, "discretisation warm-up skipped: %r", exc)
        return

    def run() -> None:
        """Categorise the private copy of the raw frame (the result is dropped; the edge memo keeps what the real pass needs)."""
        try:
            from mlframe.feature_selection.filters.mrmr import categorize_dataset

            categorize_dataset(
                df=frame, method=self.quantization_method, n_bins=self.quantization_nbins, dtype=self.quantization_dtype,
                max_categorical_cardinality=getattr(self, "max_categorical_cardinality", None), categorical_fold_min_support=_fold_support(self), missing_strategy=self.nan_strategy,
                binning=spec, binning_kwargs=kwargs, y_for_strategy=y_for, cache_dir=getattr(self, "cache_dir", None),
            )
        except Exception as exc:
            logger.debug("discretisation warm-up failed: %r", exc)

    import threading
    import weakref

    worker = threading.Thread(target=run, name="discretize-warmup", daemon=True)  # parallel-guarded: started only when the threading layer takes two threads
    with _WARMUPS_LOCK:
        _WARMUPS[id(self)] = (weakref.ref(self), worker)
    worker.start()


@fe_timed("stage:discretize_inputs")
def _discretize_inputs(self, _is_polars_input, X, target_names):
    """Discretise the input frame (targets included) into per-column bin codes via ``categorize_dataset``, resolving the NaN
    strategy, the adaptive nbins strategy and its kwargs, and the supervised signal the supervised strategies need.
    Returns the strategy, the frame that was binned, and the codes' columns, matrix and per-column bin counts."""
    from mlframe.feature_selection.filters.mrmr import (
        categorize_dataset,
    )

    with _WARMUPS_LOCK:
        entry = _WARMUPS.pop(id(self), None)
    if entry is not None and entry[0]() is self:
        entry[1].join()
    if self.nan_strategy in ("ffill_bfill",):
        # Legacy path retained so runs from before the separate-bin NaN default stay reproducible.
        if _is_polars_input:
            _x_for_cat = X.fill_null(strategy="forward").fill_null(strategy="backward")
        else:
            _x_for_cat = X.ffill().bfill()
        _strategy_for_categorize = "fillna_zero"  # any residual NaN -> 0 (legacy)
    else:
        _x_for_cat = X
        _strategy_for_categorize = self.nan_strategy
    # Hand the binning spec (``binning_scheme`` x ``nbins_rule`` x ``nbins_cap``) to categorize_dataset so the per-column bin counts of the rule (rice_capped, Sturges, Freedman-Diaconis, ...) or the
    # scheme (MDLP, optimal_joint, ...) take effect inside fit(); with ``nbins_rule='fixed'`` the fixed ``quantization_nbins`` discretiser runs.
    return _discretize_inputs_part1(self, spec_from_estimator(self), target_names, _x_for_cat, categorize_dataset, _strategy_for_categorize)


def _null_strategy_kwargs_with_plan_cache(binning: BinningSpec, kwargs: Any) -> Any:
    """``kwargs`` of the supervised binning of a permutation, with an ``OptimalJointPlanCache`` added for ``optimal_joint`` (MLFRAME_OJ_PLAN_CACHE=0 keeps the plain search)."""
    if binning.scheme == "optimal_joint" and os.environ.get("MLFRAME_OJ_PLAN_CACHE", "1") != "0":
        from mlframe.feature_selection.filters._adaptive_nbins import OptimalJointPlanCache

        return {**(kwargs or {}), "optimal_joint_plan_cache": OptimalJointPlanCache()}
    return kwargs


def _attach_column_hook(codes_fn: Any, binner: Any, y_raw: np.ndarray, n_cols: int) -> None:
    """Give the null hook ``codes_fn`` a ``column(row_perm, col)`` that bins one column alone under the permuted target (a candidate's confirmation needs one column per permutation)."""
    if binner is None:
        return

    def _honest_null_column(row_perm, col):
        """``(codes, bin count)`` of column ``col`` alone under the target permuted by ``row_perm``, or ``None`` (an engineered column appended after binning)."""
        if int(col) >= n_cols:
            return None
        return binner.column(y_raw[np.asarray(row_perm, dtype=np.int64)], int(col))

    codes_fn.column = _honest_null_column
    codes_fn.binner = binner  # the fused optimal_joint / cv floor (``_honest_oj_fused``) reads the binner's plans and code rows directly
    codes_fn.y_raw = y_raw


#: Strategies whose honest null re-bins through ``PermutedTargetBinner``: ``optimal_joint`` (a handful of edge sets per column) and the mah family (edges from the column and the permuted target
#: alone; the binner skips the whole-frame ``categorize_dataset`` pass of every permutation and memoises the code column of each edge set).
_NULL_BINNER_STRATEGIES = ("optimal_joint", "mah")


def _make_null_binner(self: Any, binning: BinningSpec, x_for_cat: Any, cols: Any, dependent: set, fixed_codes: Any, strategy_for_categorize: Any, strategy_kwargs: Any) -> Any:
    """The binner that re-bins the target-dependent columns under permuted targets (see ``PermutedTargetBinner``), or ``None`` when the strategy or the frame is not covered.

    ``optimal_joint`` takes a handful of edge sets per column over the permutations: a binner that prepares the frame once and memoises the code column of each edge set replaces the whole-frame
    ``categorize_dataset`` pass per permutation (MLFRAME_OJ_NULL_BINNER=0 restores it)."""
    if binning.scheme not in _NULL_BINNER_STRATEGIES or os.environ.get("MLFRAME_OJ_NULL_BINNER", "1") == "0":
        return None
    from mlframe.feature_selection.filters.discretization.shared import PermutedTargetBinner

    dep_df = x_for_cat if fixed_codes is None else x_for_cat[[c for c in x_for_cat.columns if str(c) in dependent]]
    if not PermutedTargetBinner.supported(dep_df):
        return None
    binner = PermutedTargetBinner(dep_df, strategy_for_categorize, binning, strategy_kwargs, _code_alloc_dtype(self), out_cols=[str(c) for c in cols], fixed=fixed_codes)
    return binner if binner.ok else None


def _install_honest_null_hook(
    self: Any, *, categorize_dataset: Any, _x_for_cat: Any, cols: Any, data: Any, nbins: Any, _y_for_strategy: Any, _binning: BinningSpec,
    _binning_kwargs: Any, _strategy_for_categorize: Any, _early_spec: Any = None,
) -> None:
    """Attach the target-permutation null of supervised binning to ``self``: the codes of each permutation are re-binned on the permuted raw target. ``_early_spec``: the honest spec started
    beside the categorisation (``_honest_spec_early``), taken when it was built for these columns."""
    _y_raw_for_null = np.asarray(_y_for_strategy)

    # Only the columns whose codes depend on the target are re-binned per permutation; the others keep their observed codes (copied now, so a later in-place
    # edit of ``data`` cannot change them).
    _dependent_names = _target_dependent_columns(_x_for_cat, cols, include_categorical=getattr(self, "categorical_fold_strategy", "frequency") == "target_stat")
    _dependent: set = _dependent_names if _dependent_names is not None else set()
    _fixed_codes = None
    if _dependent_names is not None and len(_dependent) < len(cols):
        _fixed_codes = {str(c): (np.array(data[:, j]), int(nbins[j])) for j, c in enumerate(cols) if str(c) not in _dependent}

    # The cross-validated bin-count search (``optimal_joint``) splits and bins the SAME column for every permutation; only the target changes. A plan cache keeps the target-independent part per
    # column, so a permutation costs the fold scoring only (identical edges; MLFRAME_OJ_PLAN_CACHE=0 restores the uncached search).
    _null_strategy_kwargs = _null_strategy_kwargs_with_plan_cache(_binning, _binning_kwargs)

    _binner = _make_null_binner(self, _binning, _x_for_cat, cols, _dependent, _fixed_codes, _strategy_for_categorize, _null_strategy_kwargs)

    def _honest_null_codes_uncached(row_perm):
        """Codes of every column re-binned on the RAW target permuted by ``row_perm`` (same columns, same order as ``data``)."""
        y_perm = _y_raw_for_null[np.asarray(row_perm, dtype=np.int64)]
        _fast = _binner.codes(np.asarray(y_perm)) if _binner is not None else None
        if _fast is not None:
            return _fast[0], np.asarray(_fast[2], dtype=np.int64)
        d_perm, _c_perm, nb_perm = categorize_dataset(
            df=_x_for_cat if _fixed_codes is None else _x_for_cat[[c for c in _x_for_cat.columns if str(c) in _dependent]],
            method=self.quantization_method,
            n_bins=self.quantization_nbins,
            dtype=_code_alloc_dtype(self),
            max_categorical_cardinality=getattr(self, "max_categorical_cardinality", None), categorical_fold_min_support=_fold_support(self), categorical_fold_target=_fold_target(self, y_perm),
            missing_strategy=_strategy_for_categorize,
            binning=_binning,
            binning_kwargs=_null_strategy_kwargs,
            y_for_strategy=np.asarray(y_perm),
            cache_dir=None,
        )
        # Align to the original column order by name: a permuted-target categorisation may drop a column, and the
        # null must read the same column index the observed codes use. A dropped column carries no MI (0 bins).
        _pos = {str(c): j for j, c in enumerate(_c_perm)}
        _n_rows = d_perm.shape[0]
        # int16 when every code fits (the memo below stores int16 anyway; the int64 matrix was 8 bytes a cell per permutation), int64 otherwise
        _aligned_dtype = np.int16 if (d_perm.size == 0 or int(d_perm.max()) < np.iinfo(np.int16).max) and not _fixed_codes else np.int64
        _codes_aligned = np.zeros((_n_rows, len(cols)), dtype=_aligned_dtype)
        _nb_aligned = np.ones(len(cols), dtype=np.int64)
        for j, c in enumerate(cols):
            k = _pos.get(str(c))
            if k is not None:
                _codes_aligned[:, j] = d_perm[:, k]
                _nb_aligned[j] = int(nb_perm[k])
            elif _fixed_codes is not None and str(c) in _fixed_codes:
                _codes_aligned[:, j], _nb_aligned[j] = _fixed_codes[str(c)]
        return _codes_aligned, _nb_aligned

    # The screen floor is computed once before and once after the feature-engineering step, with the same seed and row count, hence the same sequence of row
    # permutations, and the re-binned codes of the input columns depend on nothing else: the second pass would repeat every re-binning of the first. Memoise by the
    # content of the permutation, stored narrow, up to a byte budget (a larger frame is simply not cached). The cache is dropped at the end of the fit.
    _memo: dict = {}
    _memo_bytes = [0]

    def _honest_null_codes(row_perm):
        """``_honest_null_codes_uncached`` memoised by the content of ``row_perm``; every call returns fresh int64 arrays."""
        perm = np.ascontiguousarray(np.asarray(row_perm, dtype=np.int64))
        key = hashlib.blake2b(array_buffer(perm), digest_size=16).digest()
        hit = _memo.get(key)
        if hit is not None:
            return hit[0], hit[1].copy()
        codes, nb = _honest_null_codes_uncached(perm)
        compact = codes if codes.dtype == np.int16 else codes.astype(np.int16) if codes.size == 0 or int(codes.max()) < np.iinfo(np.int16).max else codes
        if _memo_bytes[0] + compact.nbytes + nb.nbytes <= _HONEST_NULL_MEMO_BYTES:
            _memo[key] = (compact, nb.copy())
            _memo_bytes[0] += compact.nbytes + nb.nbytes
        return codes, nb

    def _clear_memo():
        """Drop the memoised re-binned codes (called when the fit ends)."""
        _memo.clear()
        _memo_bytes[0] = 0

    _honest_null_codes.clear_memo = _clear_memo  # type: ignore[attr-defined]

    _attach_column_hook(_honest_null_codes, _binner, _y_raw_for_null, len(cols))

    # Numba spec for the honest null (see _mdlp_honest_njit): only the strategies the njit chain covers (``honest_spec_args``) get one; the others keep the categorise-per-permutation path.
    from ._honest_spec_early import honest_spec_args

    _spec_args = honest_spec_args(self, _binning, _binning_kwargs, _y_raw_for_null)
    if _spec_args is not None:
        _have, _spec = _early_spec.take(cols, _spec_args) if _early_spec is not None else (False, None)
        if not _have:
            from mlframe.feature_selection.filters._honest_spec import build_honest_spec

            _spec = build_honest_spec(X=_x_for_cat, cols=list(cols), y_raw=_spec_args[0], max_depth=_spec_args[1], method=_spec_args[2])
        setattr(_honest_null_codes, "spec", _spec)  # noqa: B010 - the nested function carries its spec as an attribute
    elif _early_spec is not None:
        _early_spec.wait()
    self._honest_null_codes_fn = _honest_null_codes


def _strategy_kwargs(self: Any, _binning: BinningSpec) -> Any:
    """The ``binning_kwargs`` of the categorisation: the user's, with the cardinality cap's ``max_depth`` and the shared adaptive-bin ceiling added as defaults."""
    _binning_kwargs = getattr(self, "binning_kwargs", None)
    # When capping cardinality for the compact-codes int8 goal, also bound the NUMERIC side: the supervised MDLP (fayyad_irani) recursion can emit up to 2**max_depth
    # intervals (default max_depth=8 -> ~256), which would exceed int8 just like a high-card categorical. Cap max_depth to floor(log2(cap)) so numeric bins <= cap too
    # (unless the user pinned max_depth explicitly). This makes max_categorical_cardinality a single knob for a universally-narrow codes matrix - categorical tail
    # folded AND numeric intervals bounded.
    _cap = getattr(self, "max_categorical_cardinality", None)
    if _cap and int(_cap) < 255 and _binning.mdlp_family:  # at the default cap the default depth (<= 256 intervals) already fits
        _md = max(2, int(np.floor(np.log2(int(_cap)))))
        _binning_kwargs = dict(_binning_kwargs or {})
        _binning_kwargs.setdefault("max_depth", _md)
        # The cap is deliberate (a narrow codes matrix) but it limits the numeric intervals of an MDLP column to 2**depth, which changes the selection on a column that wants more: say so once.
        if "max_depth" not in (getattr(self, "binning_kwargs", None) or {}):
            log_throttle(
                logger, "_binning.mdlp_depth_cap", logging.INFO,
                "binning_scheme=%r: max_categorical_cardinality=%s caps the MDLP recursion at max_depth=%d, i.e. at most %d intervals per numeric column; pass binning_kwargs={'max_depth': ...} or raise max_categorical_cardinality (255 and above leaves the default depth) to allow more.",
                _binning.scheme, int(_cap), _md, 2**_md,
            )
    # Constructor-level shared adaptive-bin-count ceiling of the schemes that pick their own count (bayesian_blocks, mah, optimal_joint; the count rules of the
    # quantile / uniform schemes are bounded by ``nbins_cap``) - see MRMR.__init__'s max_adaptive_nbins docstring and _adaptive_nbins.MAX_ADAPTIVE_NBINS). setdefault
    # so an explicit per-method override in binning_kwargs (e.g. "knuth_m_max_cap") still wins.
    _max_adaptive_nbins = getattr(self, "max_adaptive_nbins", None)
    if _max_adaptive_nbins is not None:
        _binning_kwargs = dict(_binning_kwargs or {})
        _binning_kwargs.setdefault("max_adaptive_nbins", int(_max_adaptive_nbins))
    return _binning_kwargs


def _categorical_cardinalities(x_for_cat: Any, limit: int = 64) -> "list[int] | None":
    """Distinct counts of the categorical columns of the frame (the first ``limit`` of them), ``None`` when they cannot be read."""
    try:
        if hasattr(x_for_cat, "select_dtypes"):
            cat = x_for_cat.select_dtypes(include=("category", "object", "string", "bool"))
            return [int(cat[c].nunique(dropna=True)) for c in list(cat.columns)[:limit]]
        import polars as pl

        if isinstance(x_for_cat, pl.DataFrame):
            return [int(x_for_cat[c].n_unique()) for c, dt in list(x_for_cat.schema.items()) if dt in (pl.Utf8, pl.String, pl.Categorical, pl.Boolean)][:limit]
    except Exception as exc:  # the plan then bounds the categorical codes by the cap alone
        logger.debug("mrmr: categorical cardinalities unavailable for the code-storage plan: %r", exc)
    return None


def _plan_code_storage_for_fit(self: Any, binning: BinningSpec, binning_kwargs: Any, x_for_cat: Any) -> Any:
    """Resolve the code dtype from this fit's binning settings, record it as ``code_storage_plan_`` and return the plan (``quantization_dtype`` is a hint: see ``plan_code_storage``)."""
    from mlframe.feature_selection.filters.discretization.shared import plan_code_storage

    plan = plan_code_storage(
        n_bins=int(self.quantization_nbins),
        method=str(self.quantization_method),
        binning=binning,
        binning_kwargs=binning_kwargs,
        max_adaptive_nbins=int(getattr(self, "max_adaptive_nbins", 256) or 256),
        max_categorical_cardinality=getattr(self, "max_categorical_cardinality", None),
        categorical_cardinalities=_categorical_cardinalities(x_for_cat),
        user_dtype=self.quantization_dtype,
    )
    self.code_storage_plan_ = plan.as_dict()
    self._code_alloc_dtype = plan.alloc_dtype
    logger.info("mrmr: code storage %s (max code %d): %s", np.dtype(plan.storage_dtype).name, plan.bound, "; ".join(plan.reasons))
    return plan


def _discretize_inputs_part1(
    self: Any, _binning: BinningSpec, target_names: Any, _x_for_cat: Any, categorize_dataset: Any, _strategy_for_categorize: Any,
) -> tuple[Any, ...]:
    """Extracted block of ``_discretize_inputs`` (part 1); returns ``(binning, x_for_cat, cols, data, nbins)``."""
    _binning_kwargs = _strategy_kwargs(self, _binning)
    _plan_code_storage_for_fit(self, _binning, _binning_kwargs, _x_for_cat)
    # The supervised strategies (mdlp / optimal_joint) need y. Pull the raw target column from the input frame - categorize_dataset is called with _x_for_cat which is
    # a DataFrame; the target column is one of its members (target injection happens upstream in _mrmr_fit_impl).
    _y_for_strategy = None
    if _binning.supervised:
        # Use the first target column as the supervised signal.
        if target_names:
            try:
                if hasattr(_x_for_cat, "to_numpy"):
                    _y_for_strategy = np.asarray(_x_for_cat[target_names[0]])
                else:
                    _y_for_strategy = np.asarray(_x_for_cat[target_names[0]])
            except Exception as exc:
                logger.warning("mrmr: y coercion for discretization-strategy selection failed: %r", exc, exc_info=True)
                _y_for_strategy = None
    _fold_codes = None
    if getattr(self, "categorical_fold_strategy", "frequency") == "target_stat" and target_names:
        _fold_codes = _fold_target(self, np.asarray(_x_for_cat[target_names[0]]))
    from ._honest_spec_early import start_early_honest_spec

    _early_spec = start_early_honest_spec(self, _binning, _binning_kwargs, _x_for_cat, _y_for_strategy)  # the honest spec of a supervised MDLP fit, built beside the categorisation
    try:
        data, cols, nbins = categorize_dataset(
            df=_x_for_cat,
            method=self.quantization_method,
            n_bins=self.quantization_nbins,
            dtype=_code_alloc_dtype(self),
            max_categorical_cardinality=getattr(self, "max_categorical_cardinality", None), categorical_fold_min_support=_fold_support(self), categorical_fold_target=_fold_codes,
            missing_strategy=_strategy_for_categorize,
            binning=_binning,
            binning_kwargs=_binning_kwargs,
            y_for_strategy=_y_for_strategy,
            cache_dir=getattr(self, "cache_dir", None),
        )
    except Exception:
        if _early_spec is not None:
            _early_spec.wait()
        raise
    logger.debug("categorized.")
    # Supervised binning fits its cut points on the target, so the significance null must re-bin on every permuted target with the SAME production categorisation; a
    # null that permutes y over fixed codes cannot see the in-sample bias of those cuts. The closure is stripped from pickles (see MRMR.__getstate__).
    _supervised = _y_for_strategy is not None and _binning.supervised
    if _supervised:
        _install_honest_null_hook(
            self,
            categorize_dataset=categorize_dataset,
            _x_for_cat=_x_for_cat,
            cols=cols,
            data=data,
            nbins=nbins,
            _y_for_strategy=_y_for_strategy,
            _binning=_binning,
            _binning_kwargs=_binning_kwargs,
            _strategy_for_categorize=_strategy_for_categorize,
            _early_spec=_early_spec,
        )
    else:
        if _early_spec is not None:
            _early_spec.wait()
        self._honest_null_codes_fn = None
    return None if _binning.is_fixed else _binning, _x_for_cat, cols, data, nbins
