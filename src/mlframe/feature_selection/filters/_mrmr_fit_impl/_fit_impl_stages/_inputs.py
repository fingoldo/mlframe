"""Input-frame preparation stages of ``_fit_impl``."""

from __future__ import annotations

# --- imports (managed) ---
from typing import Any

import numpy as np
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
import pandas as pd
from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_core import _NULLABLE_DENSIFY_EAGER_MAX_BYTES
from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_core import logger
# --- end imports ---


# A discrete integer target with 3..this many distinct values is read as nominal class labels, not an ordinal measurement.
_NOMINAL_TARGET_MAX_CLASSES = 20


def _is_nominal_multiclass_target(y) -> bool:
    """Whether ``y`` is a 1-D integer/bool target with 3 to ``_NOMINAL_TARGET_MAX_CLASSES`` distinct values, so its label order carries no meaning."""
    arr = np.asarray(y)
    if arr.ndim != 1 or arr.dtype.kind not in "iub":
        return False
    return 3 <= int(np.unique(arr).size) <= _NOMINAL_TARGET_MAX_CLASSES


def _densify_dtype(col: "pd.Series") -> Any:
    """Float dtype a nullable column is densified to: the fit's float dtype, or double precision for an integer column with values above 2^24, which float32 would merge (epoch
    timestamps or ids one apart becoming one value; ``categorize_dataset`` keeps such integers distinct only while they are still integers)."""
    dt = _crit_np_dtype()
    if np.dtype(dt).itemsize < 8 and getattr(col.dtype, "kind", "O") == "f":
        # a masked float column keeps its own width (Float64 stays float64); only a source already <= float32 is narrowed
        try:
            src_width = int(np.dtype(col.dtype.numpy_dtype).itemsize)
        except (AttributeError, TypeError):
            src_width = 8
        return np.float64 if src_width >= 8 else dt  # Intentional float64: source column already double width
    if np.dtype(dt).itemsize < 8 and getattr(col.dtype, "kind", "O") in ("i", "u"):
        lo, hi = col.min(), col.max()
        if lo is not pd.NA and hi is not pd.NA and lo == lo and max(abs(int(lo)), abs(int(hi))) > 2**24:
            return np.float64  # Intentional float64: integers above 2^24 are not exact in float32
    return dt


def _stash_fe_targets(self, _y_np, X):
    """Stash the targets the FE stages fit against (rank-transformed y for auto-escalation, raw continuous y for the prewarp ALS)."""
    self._fe_escalation_nominal_target_ = _is_nominal_multiclass_target(_y_np)
    try:
        _y_esc_arr = _y_np
        if _y_esc_arr.ndim == 1 and _y_esc_arr.dtype.kind in "fiub" and len(_y_esc_arr) == len(X):
            # average ranks (0-based): tied target values share one rank instead of being ordered by row position
            from scipy.stats import rankdata

            _y_esc_rank = (rankdata(_y_esc_arr, method="average") - 1.0).astype(_crit_np_dtype(), copy=False)
            self._fe_escalation_y_rank_ = _y_esc_rank / max(len(_y_esc_rank) - 1, 1)
        else:
            self._fe_escalation_y_rank_ = None
    except Exception as exc:
        logger.warning("mrmr: FE-escalation y-rank computation failed; rank unavailable this fit: %r", exc, exc_info=True)
        self._fe_escalation_y_rank_ = None

    # PREWARP ALS RECONSTRUCTION TARGET: stash the RAW CONTINUOUS y so the pair-search rank-1 ALS warp reconstructs against the faithful continuous target rather than
    # the coarse equal-frequency screening codes the target-rebin guard (above) produces. The guard correctly coarsens ``classes_y`` for the MI screen/gates, but a
    # least-squares f(a)*g(b) reconstruction loses fidelity on a
    # non-monotone product when fit to 10-bin codes (measured |corr| 0.97 -> 0.88).
    # Unlike the escalation rank-y this is the raw VALUES (the supervised MDLP-quality signal the ALS needs; rank-y only recovered 0.88 -> 0.88 in benchmarking). Same
    # leak-safety: a fit-time supervised target whose emitted recipe stays a closed-form function of x. Deleted at fit end (transient, keeps the pickle slim).
    # Non-numeric / multi-output y -> None (ALS falls back to ``classes_y`` codes).
    try:
        _y_pw_arr = _y_np
        if _y_pw_arr.ndim == 1 and _y_pw_arr.dtype.kind in "fiub" and len(_y_pw_arr) == len(X):
            self._fe_prewarp_y_continuous_ = np.ascontiguousarray(_y_pw_arr, dtype=_crit_np_dtype())
        else:
            self._fe_prewarp_y_continuous_ = None
    except Exception as exc:
        logger.warning("mrmr: prewarp continuous-y stash failed; ALS reconstruction target unavailable: %r", exc, exc_info=True)
        self._fe_prewarp_y_continuous_ = None


def _finalise_feature_names_in(self, X, _all_cols, _engineered_names_set, verbose):
    """Set ``feature_names_in_`` to the caller's input columns, never the engineered ones an FE stage appended."""
    if isinstance(X, pd.DataFrame) and X.columns.has_duplicates:
        # Layer 64 defense: keep only the FIRST occurrence of each duplicate-label column position in X. The engineered rosters and the recipe ledger are NOT pruned
        # here - the recipe is what the transform path uses to re-emit the column, so dropping the name from the roster would break ``transform`` (it tries to look up the
        # support_ name in the input X, doesn't find the recipe replay output, and raises "MRMR.transform: N/K selected columns missing from input X"). The duplicate is
        # purely a fit-time X-frame artefact (one FE stage re-emitted a column another stage already appended); the recipe replay produces a single canonical column at
        # transform time.
        _seen_cols: set[str] = set()
        _keep_positions: list[int] = []
        _shadowed_eng_names: set[str] = set()
        _n_dropped = 0
        for _i, _c in enumerate(_all_cols):
            if _c in _seen_cols:
                if _c in _engineered_names_set:
                    _shadowed_eng_names.add(_c)
                _n_dropped += 1
                continue
            _seen_cols.add(_c)
            _keep_positions.append(_i)
        X = X.iloc[:, _keep_positions].copy()
        _all_cols = X.columns.tolist()
        if verbose:
            logger.warning(
                "MRMR.fit: pruned %d duplicate column label(s) before "
                "target injection; engineered names shadowed (kept "
                "first occurrence + recipe ledger entry intact): %s",
                _n_dropped,
                sorted(_shadowed_eng_names),
            )
    # When embedding/text passthrough narrowed X above, ``_all_cols`` lacks the passthrough columns; ``feature_names_in_`` must still reflect the FULL user-facing
    # input (passthrough columns included, in their original positions) so the sklearn ``n_features_in_`` contract matches transform's input width. The passthrough
    # indices are re-appended to ``support_`` at fit-end so transform re-emits them.
    _names_source = getattr(self, "_passthrough_full_columns_", None) if self._passthrough_features_ else None
    if _names_source is not None:
        _fni = [c for c in _names_source if c not in _engineered_names_set]
    else:
        _fni = [c for c in _all_cols if c not in _engineered_names_set]
    return X, _fni


def _prepare_input_frame(self, X, verbose):
    """Bring X to a pandas frame MI discretisation can read: numpy -> DataFrame, embedding/free-text passthrough, nullable dtypes densified."""
    if isinstance(X, np.ndarray):
        X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])  # copy-ok: the caller's array
        self._feature_names_in_synthesized_ = True
    else:
        self._feature_names_in_synthesized_ = False

    # EMBEDDING / FREE-TEXT PASSTHROUGH. MI discretisation needs scalar (hashable, orderable) cells; embedding-vector columns (object cells = list/ndarray) and
    # long free-text columns violate that and would crash the discretiser or mis-bin into a useless ~N-level categorical. Detect them here and EXCLUDE them from
    # the working frame so the screen / FE / MI never see them, but PASS THEM THROUGH to the transform output unchanged - the learnable-embedding MLP / recurrent
    # network (and the ``_encode_emb_text_fit`` boundary encoder) are the correct consumers. ``feature_names_in_`` (set below from the full pre-narrow column list)
    # still counts them so the sklearn ``n_features_in_`` contract matches the user's input width; the passthrough indices are re-appended to ``support_`` at
    # fit-end. Default ON (a corrective mechanism; the legacy crash/drop was silently wrong); set ``embedding_passthrough=False`` for the legacy behaviour.
    self._passthrough_features_ = []
    if getattr(self, "embedding_passthrough", True) and isinstance(X, pd.DataFrame):
        from mlframe.feature_selection.filters._mrmr_passthrough import detect_passthrough_columns

        _emb_cols, _text_cols = detect_passthrough_columns(
            X,
            detect_embeddings=getattr(self, "embedding_passthrough_detect_embeddings", True),
            detect_text=getattr(self, "embedding_passthrough_detect_text", True),
        )
        _passthrough = list(_emb_cols) + [c for c in _text_cols if c not in _emb_cols]
        if _passthrough:
            self._passthrough_features_ = _passthrough
            # Column-subset selection shares the underlying column buffers (no row copy) - RAM-safe on 100+ GB frames. The original full column order is recovered
            # at fit-end from ``feature_names_in_`` (built from the pre-narrow list below) so the re-appended passthrough indices land at their true positions.
            _passthrough_set = set(_passthrough)
            _keep_cols = [c for c in (X.columns.tolist() if hasattr(X.columns, "tolist") else list(X.columns)) if c not in _passthrough_set]
            self._passthrough_full_columns_ = X.columns.tolist() if hasattr(X.columns, "tolist") else list(X.columns)
            X = X[_keep_cols]
            if verbose:
                logger.info(
                    "MRMR.fit: routing %d non-scalar column(s) THROUGH feature selection unchanged (embeddings=%s, text=%s); they bypass the MI screen and reach the estimator raw.",
                    len(_passthrough),
                    _emb_cols,
                    _text_cols,
                )

    # NULLABLE-DTYPE DENSIFICATION (gaps_fe_masking-09). A pandas masked-array frame (Int64 / Float64 / boolean +
    # pd.NA) is NOT what the screen / FE-pair numba kernels and the ``dtype.kind=="f"`` NaN guard expect:
    # ``DataFrame.to_numpy()`` on a mixed nullable frame yields object cells holding pd.NA (NOT float64+NaN), so numeric FE families (e.g. conditional_gate) silently
    # skip those columns and the SELECTION diverges from the dense-float64 fit. Densify masked numeric / boolean columns to float (float64 for Float64 / large ints,
    # pd.NA -> NaN) so every downstream path is dtype-agnostic. Categorical / string extension columns are left untouched for categorize_dataset (their ``dtype.kind``
    # is 'O' / 'U', not in the masked numeric set). Default ON: a corrective mechanism (the legacy silent column-skip was wrong), no flag.
    if isinstance(X, pd.DataFrame):
        from mlframe.feature_selection.filters._fe_frame_ops import fe_column_dtype

        _nullable_num = [c for c, _dt in ((c, fe_column_dtype(X, c)) for c in X.columns) if pd.api.types.is_extension_array_dtype(_dt) and getattr(_dt, "kind", "O") in ("i", "u", "f", "b")]
        if _nullable_num:
            # A single ``assign`` of every nullable column materialises all the float64 arrays before building the frame (peak ~2x the nullable-column bytes); above the
            # threshold densify one column per ``assign`` so each intermediate frame is freed and peak extra RAM stays ~one column. ``assign`` returns a new frame either way,
            # so the caller's frame is never mutated - the densification stays RAM-safe on 100+ GB frames.
            if len(X) * len(_nullable_num) * 8 <= _NULLABLE_DENSIFY_EAGER_MAX_BYTES:
                X = X.assign(**{c: X[c].astype(_densify_dtype(X[c])) for c in _nullable_num})
            else:
                for _nc in _nullable_num:
                    X = X.assign(**{_nc: X[_nc].astype(_densify_dtype(X[_nc]))})
            if verbose:
                logger.info(
                    "MRMR.fit: densified %d nullable masked column(s) to float (NaN-preserving): %s",
                    len(_nullable_num),
                    _nullable_num[:8],
                )
    return _with_object_column_index(X)


def fit_working_frame(X: Any) -> Any:
    """The fit's own working frame of the pandas ``X``: a shallow copy (the caller's frame keeps its own index, the columns share their buffers) with a column memo (``enable_column_memo``)
    and, when pandas keeps the labels as arrow-backed strings, an object-dtype column index. The fit walks the labels many times (about 40 passes and 260000 label lookups at 10000
    columns): an arrow string index yields each label through pyarrow (18 ms a pass against 1.7 ms) and looks a label up 3.6 times more slowly. The labels are the same strings, so the
    names the fit records do not change. A frame that is already the working frame is returned as it is."""
    if not isinstance(X, pd.DataFrame):
        return X
    from mlframe.feature_selection.filters._fe_frame_ops import enable_column_memo

    if X.__dict__.get("_mlframe_column_arrays") is not None:  # already the fit's own working frame
        return X
    cols = X.columns
    out = X.copy(deep=False)  # the fit's own frame: its column memo never pins the caller's blocks
    if not (cols.dtype == object or not pd.api.types.is_string_dtype(cols.dtype) or isinstance(cols, pd.MultiIndex)):
        out.columns = pd.Index(cols.tolist(), dtype=object, name=cols.name)
    return enable_column_memo(out)


_with_object_column_index = fit_working_frame  # the name the fit stages call it by


def _categorical_var_names(_is_polars_input, X):
    """Names of the categorical columns of X (string, categorical, enum, boolean dtypes), read from the schema."""
    if _is_polars_input:
        # Polars schema-driven detection; mirrors categorize_dataset's _is_pl_cat.
        import polars as _pl

        _CAT_DTYPES_FOR_VARS = {_pl.Utf8, _pl.String, _pl.Categorical, _pl.Boolean}
        categorical_vars_names = [name for name, dt in X.schema.items() if dt in _CAT_DTYPES_FOR_VARS or (hasattr(_pl, "Enum") and isinstance(dt, _pl.Enum))]
    else:
        categorical_vars_names = X.head().select_dtypes(include=("category", "object", "string", "bool")).columns.values.tolist()
    return categorical_vars_names


def _inject_targets(self, y, X):
    """Append the target column(s) to X as ``<prefix>_<i>`` so discretisation bins them with the features. Polars frames get a new
    frame sharing buffers; a pandas frame is modified in place and registered for cleanup, so a later raise in ``fit``
    still strips the injected columns from the caller's frame. Returns the frame, whether it is Polars, and the target names."""
    from mlframe.feature_selection.filters.mrmr.shared import target_to_numpy_values as _target_to_numpy_values

    target_prefix = self._resolve_target_prefix()
    y_shape = y.shape
    if len(y_shape) == 2:
        y_shape = y_shape[1]
    else:
        y_shape = 1
    target_names = [target_prefix + "_" + str(i) for i in range(y_shape)]

    vals = _target_to_numpy_values(y)
    vals = self._coerce_target_dtype(vals)

    # Native Polars support - no `.to_pandas()` copy. Production frames are 100+ GB; full materialization
    # would OOM. Use Polars-native ops when the input is pl.DataFrame.
    _is_polars_input = False
    try:
        import polars as pl  # local alias; safe even if pl is already imported module-scope

        _is_polars_input = isinstance(X, pl.DataFrame)
    except ImportError:
        pass

    # Track the caller-visible pandas frame so the ``finally`` below can always drop the injected target columns even if ``fit`` raises mid-way (e.g.
    # categorize_dataset / screen_predictors / cat-FE step). Pre-fix code dropped only on the happy path, so a raised exception left ``targ_*`` columns on the
    # caller's frame; downstream pipelines then baked them into ``feature_names_in_`` and crashed on ``transform``.
    _caller_pandas_frame = None
    if _is_polars_input:
        # Polars is immutable; with_columns returns a new frame sharing buffers with X - no data copy.
        target_series = [pl.Series(name, vals[:, i] if vals.ndim == 2 else vals) for i, name in enumerate(target_names)]
        X = X.with_columns(target_series)
    else:
        # Multilabel target (N, K): pass through unchanged so each column maps to its target_names entry. Previous .reshape(-1, 1) only worked for 1-D y; crashed on
        # multilabel with "Must have equal len keys and value when setting with an ndarray".
        _caller_pandas_frame = X
        if vals.ndim == 2:
            X.loc[:, target_names] = vals
        else:
            X.loc[:, target_names] = vals.reshape(-1, 1)
        # Register cleanup with the public ``fit`` wrapper so any later raise still strips ``targ_*``.
        self._pandas_frame_for_target_cleanup = _caller_pandas_frame
        self._target_names_for_cleanup = list(target_names)
    return X, _is_polars_input, target_names
