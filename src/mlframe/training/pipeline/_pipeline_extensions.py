"""Carved out of ``mlframe.training.pipeline``.

Re-imported at the parent's module bottom so historical
``from mlframe.training.pipeline import apply_preprocessing_extensions``
resolves transparently.
"""
from __future__ import annotations

# *****************************************************************************************************************************************************
# IMPORTS
# *****************************************************************************************************************************************************

# -----------------------------------------------------------------------------------------------------------------------------------------------------
# LOGGING
# -----------------------------------------------------------------------------------------------------------------------------------------------------

import logging
from timeit import default_timer as timer

import pandas as pd
import polars as pl
from typing import Any, Dict, Optional

from ..configs import PreprocessingExtensionsConfig
from mlframe.utils.log_throttle import log_throttle
from types import SimpleNamespace as _SimpleNamespace

logger = logging.getLogger("mlframe.training.pipeline")


def sparse_df_from_spmatrix(spmat: Any, columns: Any, index: Any) -> pd.DataFrame:
    """``pd.DataFrame.sparse.from_spmatrix`` with a guaranteed ``0`` fill value.

    pandas 3.0 changed ``DataFrame.sparse.from_spmatrix`` to default the
    per-column ``SparseDtype`` fill_value to ``nan`` (it was ``0`` through
    pandas 2.x). The structural-zero entries of a TF-IDF / one-hot CSR then
    densify to ``NaN`` downstream (``.to_numpy()`` / sklearn's input
    validation), wiping the signal -- a linear model trained on the result
    collapses to chance. Reproduced 2026-05-27: the tfidf-lift test scores
    AUROC 1.0 on pandas 2.3.3 but 0.55 on pandas 3.0.3 with everything else
    held equal.

    We relabel each column's fill_value to ``0`` by reusing the existing
    ``sp_values`` / ``sp_index`` backing arrays -- O(nnz), NO densification,
    so the large-sparse memory guarantee (the reason the sparse path exists:
    ~40 GB dense vs hundreds of MB sparse at max_features=5000 on 1M rows) is
    preserved. On pandas 2.x where the fill is already ``0`` this is a no-op.
    """
    df = pd.DataFrame.sparse.from_spmatrix(spmat, columns=columns, index=index)
    _needs_zero_fill = any(isinstance(_dt, pd.SparseDtype) and bool(pd.isna(_dt.fill_value) or _dt.fill_value != 0) for _dt in df.dtypes)
    if not _needs_zero_fill:
        return df
    from pandas.arrays import SparseArray
    _zero_sparse = pd.SparseDtype("float64", 0.0)
    _fixed = {}
    for _name in df.columns:
        _arr = df[_name].array
        _fixed[_name] = SparseArray(
            _arr.sp_values, sparse_index=_arr.sp_index,
            fill_value=0.0, dtype=_zero_sparse,
        )
    return pd.DataFrame(_fixed, index=df.index)


# Thread-count env vars must be set BEFORE Julia/PySR boots; we defer the set until the first
# ``_apply_pysr_fe`` call so importers who never touch PySR don't get their env mutated.


# PySR lives in a sibling module (this file was over the 1000-LOC house limit); re-imported here so the
# historical ``from ._pipeline_extensions import _apply_pysr_fe`` path and the call site below both work.
from ._pipeline_extensions_pysr import _apply_pysr_fe
from ._pipeline_extensions_row_wise import apply_row_wise_steps


def _has_active_extension_stage(config) -> bool:
    """True iff ``config`` activates at least one extension stage (PySR / TF-IDF / sklearn-bridge).

    Used to short-circuit ``apply_preprocessing_extensions`` BEFORE the polars->pandas down-convert: with zero active stages the conversion is pure cost (and OOM risk on 100+GB polars frames) for a function that would return the inputs unchanged anyway.
    """
    if config is None:
        return False
    if getattr(config, "pysr_enabled", False):
        return True
    if getattr(config, "tfidf_columns", None):
        return True
    if getattr(config, "row_wise_summary_stats_enabled", False):
        return True
    if getattr(config, "row_wise_extreme_columns_enabled", False):
        return True
    return any(
        getattr(config, _attr, None) is not None
        for _attr in (
            "scaler",
            "binarization_threshold",
            "kbins",
            "polynomial_degree",
            "nonlinear_features",
            "dim_reducer",
        )
    )


def _only_row_wise_summary_requested(config) -> bool:
    """True when the row-wise SUMMARY is the single active extension stage.

    The polars fastpath below can only take over when nothing else in the block needs the pandas bridge --
    tf-idf, PySR and every sklearn-bridge transform do, and the row-wise EXTREME-columns stage still has no
    polars implementation.
    """
    if config is None or not getattr(config, "row_wise_summary_stats_enabled", False):
        return False
    if getattr(config, "pysr_enabled", False) or getattr(config, "tfidf_columns", None):
        return False
    if getattr(config, "row_wise_extreme_columns_enabled", False):
        return False
    return all(
        getattr(config, _attr, None) is None
        for _attr in ("scaler", "binarization_threshold", "kbins", "polynomial_degree", "nonlinear_features", "dim_reducer")
    )


def _row_wise_summary_polars_fastpath(train, val, test, config, verbose: int = 1, out_row_wise_replay: Optional[dict] = None):
    """``(train, val, test, True)`` with the summary columns joined on, or ``(train, val, test, False)``.

    Skips the polars->pandas bridge entirely: measured 5.6x faster than converting and reducing with numpy at
    400,000 x 85, and 6.0x at 2M, because the streaming engine reduces morsels instead of materialising one
    float64 matrix of the whole frame. Order statistics are bit-identical to the numpy reference and the
    remaining stats agree to ~1e-16 -- see ``row_wise_summary_polars``'s module docstring for the table.

    Declines (returning ``False``) unless every frame is polars and the summary is the only active stage, so a
    caller with any other extension still takes the original path unchanged.
    """
    if pl is None or not _only_row_wise_summary_requested(config):
        return train, val, test, False
    frames = [f for f in (train, val, test) if f is not None]
    if not frames or not all(isinstance(f, pl.DataFrame) for f in frames):
        return train, val, test, False
    try:
        from mlframe.feature_engineering.row_wise_summary_polars import row_wise_summary_stats_polars
    except ImportError as _exc:
        logger.debug("_row_wise_summary_polars_fastpath fell back to its default after %s", type(_exc).__name__)
        return train, val, test, False

    stats = getattr(config, "row_wise_summary_stats_list", None)
    # The column list is pinned from TRAIN, exactly as the pandas path does: a column present only in val/test
    # would otherwise widen that split's output and schema-drift the fitted pipeline against it.
    # Same column rule as the pandas path: Boolean is promoted to int8 (numeric), all-null train columns are dropped.
    cols = [c for c, dtype in zip(train.columns, train.dtypes) if dtype.is_numeric() or dtype == pl.Boolean]
    if cols:
        _null_counts = train.select(cols).null_count().row(0)
        cols = [c for c, _nc in zip(cols, _null_counts) if _nc < train.height]
    if not cols:
        return train, val, test, False
    _bool_cols = {c for c in cols if train.schema[c] == pl.Boolean}

    def _apply(_df):
        """Join the summary columns onto one split, over the pinned column list it actually carries."""
        if _df is None:
            return None
        _use = [c for c in cols if c in _df.columns]
        if not _use:
            return _df
        # Passed positionally rather than through a **kwargs dict: the dict's inferred value type is a
        # union that mypy cannot match against the distinct parameter types.
        _src = _df.with_columns([pl.col(c).cast(pl.Int8) for c in _use if c in _bool_cols])
        if stats:
            return _df.hstack(row_wise_summary_stats_polars(_src, _use, stats))
        return _df.hstack(row_wise_summary_stats_polars(_src, _use))

    try:
        # ATOMIC across the three splits, for the same reason the pandas path is: a partial application
        # schema-drifts the fitted pipeline against whichever split missed out.
        _t, _v, _s = _apply(train), _apply(val), _apply(test)
    except Exception:
        logger.warning(
            "apply_preprocessing_extensions: polars row_wise_summary_stats fastpath failed; falling back to the pandas path.",
            exc_info=True,
        )
        return train, val, test, False
    if out_row_wise_replay is not None:
        out_row_wise_replay["columns"] = [str(_c) for _c in cols]
    if verbose:
        logger.info("    apply_preprocessing_extensions: row_wise_summary_stats computed natively in polars (no pandas bridge)")
    return _t, _v, _s, True


def _extension_relevant_polars_cols(df, config) -> Optional[list]:
    """Column subset of a POLARS frame that any extension stage can actually consume, or None if ``df`` isn't polars.

    Every stage downstream of the polars->pandas bridge either needs a numeric column (the sklearn-bridge
    steps and the row-wise aggregates, which run strictly after ``_filter_to_numeric`` has dropped
    everything else) or is a declared ``tfidf_columns`` text column (vectorised into numeric features, then
    dropped). A Categorical / Enum / String column that is neither is converted at full cost and discarded
    a few steps later without ever being read.

    That waste is not marginal: ``to_pandas(split_blocks=True)`` materialises pl.Enum / pl.Categorical as
    pandas ``object``, i.e. one Python ``str`` per cell. Measured on a production 2.7M-row frame, converting
    23 such columns cost 3.9 minutes -- 80% of the whole pipeline phase -- and every one of those columns
    was dropped by ``_filter_to_numeric`` immediately afterwards, with the drop's own WARN naming all 23.
    Selecting the relevant subset in polars first is a cheap schema-level operation and skips the
    materialisation entirely.
    """
    if pl is None or not isinstance(df, pl.DataFrame):
        return None
    # The preselect must not drop anything ``_filter_to_numeric`` keeps, so it mirrors that function's
    # post-bridge pandas gate rather than a plain "is this numeric in polars" test. Boolean is the one
    # dtype that disagrees in a way that matters: not ``is_numeric()`` in polars, but ``_filter_to_numeric``
    # promotes bool -> int8 BEFORE its numeric gate, so bools survive there and must survive here.
    # (Decimal is the harmless opposite: kept here, dropped by the pandas gate exactly as before. Duration
    # is excluded on BOTH sides -- see ``_filter_to_numeric``'s timedelta note for why.)
    keep = [name for name, dtype in df.schema.items() if dtype.is_numeric() or dtype == pl.Boolean]
    _kept = set(keep)
    # TF-IDF consumes its text columns after the bridge, so they must survive the preselect.
    for _col in getattr(config, "tfidf_columns", None) or ():
        if _col in df.columns and _col not in _kept:
            keep.append(_col)
            _kept.add(_col)
    return keep


def _boolish_object_columns(_df, columns=None) -> list:
    """Object-dtype columns whose non-null values are all booleans.

    A polars Boolean with ANY null converts to pandas ``object`` -- pandas' own ``bool`` dtype cannot hold NA.
    So ``select_dtypes(include="bool")`` misses it, the bool-to-int8 promotion below never fires, and the
    numeric gate then drops it as "non-numeric". A production run lost ``hide_budget`` (476,193 False / 6 True /
    2,217,431 null) exactly this way, while the log told the operator to encode it upstream -- it was already
    boolean, just nullable.
    """
    out = []
    for _c in (_df.columns if columns is None else columns):
        if _df[_c].dtype != object:
            continue
        _vals = _df[_c].dropna()
        if _vals.empty:
            continue
        # ``map(type)`` over a large column is one pass and only runs for object columns, of which a
        # post-encoder frame has few.
        if set(_vals.map(type).unique()) <= {bool}:
            out.append(_c)
    return out


def _promote_boolish(_df, _cols) -> None:
    """Cast boolish object columns to float32 IN PLACE: True->1.0, False->0.0, null->NaN.

    float32 rather than int8 because the nulls have to survive -- they are what the downstream median imputer
    exists to handle, and a column that is 82% null carries most of its signal in that very missingness.
    """
    import numpy as _np_bool

    for _c in _cols:
        _df[_c] = _df[_c].map({True: 1.0, False: 0.0}).astype(_np_bool.float32)


def _filter_to_numeric(_df, keep_cols=None):
    """Drop non-numeric columns and bool-to-int8 promote in place, returning ``(filtered_view, dropped_names)``.

    Module-level (not nested inside ``apply_preprocessing_extensions``) so the regression sensor for the 100GB no-copy rule can import it directly. Caller-frame mutation contract: bool columns ARE promoted to int8 in the caller's frame -- this is the documented price of obeying the no-full-frame-copy rule on 100+GB workloads. The float / numeric columns are exposed via a column-subset view; ``_df[_num_cols]`` returns a view that shares the underlying block buffers with the caller's frame for the unchanged columns.

    Cross-split parity: ``keep_cols`` pins the column set decided on TRAIN so val/test keep exactly the same columns (mirrors the ``_all_null_cols`` cross-split alignment). Without it, a per-split ``select_dtypes`` recompute can diverge (a column numeric on train but object on val, or vice versa) and break the downstream sklearn ``transform`` with an opaque feature-count mismatch. The caller passes ``list(train_filtered.columns)`` as ``keep_cols`` for the val/test calls.
    """
    if _df is None:
        return _df, []
    # Pre-fix this silently passed through polars DataFrames; downstream ``_df.select_dtypes(...)`` then raised AttributeError with no diagnostic naming the type. Coerce polars -> pandas explicitly; raise on truly unsupported types so the upstream caller sees the boundary.
    if not isinstance(_df, pd.DataFrame):
        if isinstance(_df, pl.DataFrame):
            # Mirror the ``apply_preprocessing_extensions._to_pandas`` Arrow split-blocks path (this file lines ~360-371): bare .to_pandas() consolidates Arrow buffers (~30x slower on wide frames + degrades pl.Enum to object dtype). self_destruct=True is safe here because the caller's _df reference is being rebound (we don't read _df after this line).
            try:
                _df = _df.to_pandas(split_blocks=True, self_destruct=True)
            except TypeError:
                _df = _df.to_pandas()
        else:
            return _df, []
    import numpy as _np_local
    # When ``keep_cols`` is pinned (val/test follow train), promote only the pinned bool columns then select exactly the pinned set, preserving cross-split column parity even if a column's per-split dtype differs.
    if keep_cols is not None:
        _keep = [c for c in keep_cols if c in _df.columns]
        for _c in _keep:
            if _df[_c].dtype == bool:
                _df[_c] = _df[_c].astype(_np_local.int8)
        # Scan only the pinned columns: the frame's other object columns (text, categoricals) are dropped below, and each
        # scanned object column costs a full map(type) pass (audit 40-F24).
        _promote_boolish(_df, _boolish_object_columns(_df, _keep))
        _dropped = [c for c in _df.columns if c not in set(_keep)]
        return _df[_keep], _dropped
    # Bool columns are numerically valid for sklearn KBins / StandardScaler / PolynomialFeatures (False=0, True=1) but ``select_dtypes(include="number")`` EXCLUDES bool dtype - the default code path silently drops useful binary features (e.g. ``is_after_ps`` event-membership flags). Cast bool -> int8 so they pass the "number" gate; int8 is the smallest dtype that round-trips True/False without precision loss.
    # The CRITICAL no-df.copy() rule (CLAUDE.md "Memory / RAM constraints") forbids a full-frame clone here -- on a 100+ GB frame that would OOM the host. An earlier form did ``_df = _df.copy()``; replaced with a per-column in-place dtype mutation. Single-column assignment is a block-level dtype swap, so the unchanged numeric columns keep their original buffers (the regression sensor asserts ``np.shares_memory`` on the float columns).
    _bool_cols = _df.select_dtypes(include="bool").columns.tolist()
    for _c in _bool_cols:
        _df[_c] = _df[_c].astype(_np_local.int8)
    # A NULLABLE boolean arrives as object dtype (pandas bool cannot hold NA), so it is invisible to the
    # select_dtypes above and would be dropped by the numeric gate as if it were free text.
    _promote_boolish(_df, _boolish_object_columns(_df))
    # ``select_dtypes(include="number")`` SELECTS timedelta64 (verified, pandas 2.3), but every downstream
    # sklearn step then dies on it: the scaler/imputer stack calls ``np.result_type`` across the frame's
    # dtypes and timedelta64 has no common dtype with float64, raising a DTypePromotionError from deep
    # inside ``sklearn.utils.validation`` that names neither the column nor this pipeline. So a timedelta
    # column never actually worked here -- it only chose between two failure modes. Exclude it explicitly
    # so it takes the documented non-numeric path instead: dropped, with the WARN that names it.
    _num_cols = [c for c in _df.select_dtypes(include="number").columns if not pd.api.types.is_timedelta64_dtype(_df[c])]
    _dropped = [c for c in _df.columns if c not in set(_num_cols)]
    return _df[_num_cols], _dropped


def _with_passthrough(outs: tuple, pre: tuple, cols: list) -> tuple:
    """Each output frame with the set-aside non-numeric ``cols`` of its pre-filter frame appended (index-aligned)."""
    if not cols:
        return outs
    result = []
    for out, src in zip(outs, pre):
        if out is None or src is None:
            result.append(out)
            continue
        present = [c for c in cols if c in src.columns and c not in out.columns]
        result.append(pd.concat([out, src[present].set_axis(out.index)], axis=1) if present else out)
    return tuple(result)


def apply_preprocessing_extensions(
    train_df: Any,
    val_df: Any,
    test_df: Any,
    config: Optional[PreprocessingExtensionsConfig],
    verbose: int = 1,
    y_train: Any = None,
    out_pysr_equations: Optional[Dict[str, str]] = None,
    out_row_wise_replay: Optional[dict] = None,
) -> tuple[Any, Any, Any, Any]:
    """Apply shared sklearn-based extensions to train/val/test after the Polars-ds pipeline.

    Returns (train, val, test, fitted_pipeline_or_None). Fastpath: when ``config``
    is None OR has zero active stages, returns inputs untouched with None pipeline.

    ``out_row_wise_replay``, when provided, receives the pinned row-wise column list and the fitted extremality
    reference predict needs to reproduce the row-wise columns; see ``apply_row_wise_steps``.

    When ``out_pysr_equations`` is provided AND the PySR stage runs, the dict is populated with ``{column_name: equation_str}`` so the caller can persist the mapping under ``metadata["pysr_equations"]`` for predict-time replay (column names are content-hashed so different seeds discover distinct columns; loaders need the equation -> column mapping to rebind predict-time features).
    """
    # Lazy import of parent-resident helpers: ``.predict`` re-imports this sibling at its bottom, so a top-level ``from .predict
    # import ...`` would create a hard cycle the meta-test flags.
    st = _SimpleNamespace()  # long-lived locals of this function (see the stage helpers below)
    from . import PreprocessingExtensionsBundle, _build_extension_steps
    # Lazy cross-package import: ``mlframe.training.core`` imports this function (see ``_phase_helpers_fit_pipeline.py``), so a top-level import here would risk
    # a cycle at module-load time; by call time both packages are already fully loaded.
    from mlframe.training.core.shared import elapsed_str as _elapsed_str
    if config is None:
        return train_df, val_df, test_df, None
    # Fastpath: zero active stages -> no work to do. Return inputs UNTOUCHED (no polars->pandas down-convert). Without this gate the function paid the full Arrow->pandas conversion on every frame even when nothing was configured, defeating the polars fastpath and risking OOM on 100+GB polars frames for a no-op call.
    if not _has_active_extension_stage(config):
        return train_df, val_df, test_df, None
    # Second fastpath: the row-wise SUMMARY alone needs no sklearn estimator, so on polars input it can be computed natively and the whole pandas bridge
    # skipped. Measured 5.6x faster at 400k x 85 and 6.0x at 2M rows, with every order statistic bit-identical to the numpy reference.
    st._t_fast, st._v_fast, st._s_fast, st._handled = _row_wise_summary_polars_fastpath(train_df, val_df, test_df, config, verbose, out_row_wise_replay)
    if st._handled:
        return st._t_fast, st._v_fast, st._s_fast, None
    # Polars input -> convert to pandas (extensions use sklearn; mixing with the polars-native fastpath would defeat the point if user opted in). Bare
    # ``df.to_pandas()`` collapses pl.Enum / pl.Categorical columns to object-dtype and copies through pyarrow's slow path. Use Arrow split-blocks bridge (~32x
    # throughput vs naive copy) and preserve Arrow-backed dtypes (pyarrow CategoricalDtype etc.) so downstream sklearn estimators don't see "object" where
    # pandas Categorical was expected. The bare ``df.to_pandas()`` fallback is the slow consolidation copy path (~30x slower on wide frames; degrades pl.Enum →
    # object). It fires only when the installed polars version predates ``split_blocks=True`` (polars < 0.20.4). Log once at WARN so operators on stale polars
    # know they are on the slow bridge; ``logger`` is the module logger so the message goes through the project's standard logging pipeline.
    _fallback_warned = [False]
    _to_pandas = _apply_preprocessing__step1_know_they_slow(_fallback_warned)

    st.t0_to_pandas = timer()
    # Narrow to the columns some stage can actually consume BEFORE paying the bridge (see
    # ``_extension_relevant_polars_cols``): converting a Categorical/Enum column materialises one Python
    # str per cell and every such column is dropped by ``_filter_to_numeric`` a few steps later anyway.
    # Pinned from TRAIN's schema and reused for val/test so all three keep an identical column set --
    # a per-split recompute could diverge exactly the way ``_filter_to_numeric``'s ``keep_cols`` guards against.
    st._keep_polars_cols = _extension_relevant_polars_cols(train_df, config)
    test_df, train_df, val_df = _apply_preprocessin_per_split_recompute_could(st._keep_polars_cols, train_df, val_df, test_df, verbose)
    st.train = _to_pandas(train_df)
    st.val = _to_pandas(val_df)
    st.test = _to_pandas(test_df)
    if verbose:
        logger.info("    apply_preprocessing_extensions.to_pandas done in %s", _elapsed_str(st.t0_to_pandas))
    if st.train is None:
        return train_df, val_df, test_df, None

    # PySR symbolic regression (step 0). Runs BEFORE TF-IDF and the sklearn
    # pipeline so that discovered equation features benefit from downstream
    # scaling, polynomial expansion, etc.
    st._pysr_transformer_holder = []
    _apply_preprocessin_scaling_polynomial_expansion_etc(config, st.train, st.val, st.test, y_train, verbose, out_pysr_equations, st._pysr_transformer_holder)
    st._pysr_transformer = st._pysr_transformer_holder[0] if st._pysr_transformer_holder else None

    # TF-IDF preflight: vectorize declared text columns and replace them with
    # numeric features before downstream sklearn steps (which expect numeric).
    #
    # Column-parity invariant: train, val, and
    # test MUST emerge from TF-IDF with the same column set. Pre-fix the
    # code only TF-IDF-expanded train and left val/test untouched when
    # the text column happened to be missing from val/test (sparse splits,
    # user typo in ``tfidf_columns`` matching only train's schema). Then
    # the downstream sklearn Pipeline, fit on train with e.g. 5050
    # columns, tried ``pipe.transform(val_with_50_cols)`` and raised a
    # shape-mismatch error that traced back to the scaler -- not TF-IDF.
    # Now: if a tfidf_column is missing from val/test, we skip it on
    # train too (WARN with the consequence) so all three splits stay
    # aligned. If it's a user typo, the typo WARN fires instead.
    st.tfidf_pipes = {}
    st.test, st.train, st.val = _apply_preprocessin_aligned_user_typo_typo(config, st.train, st.val, st.test, st.tfidf_pipes, verbose)

    _apply_preprocessing_numeric_filter(st, verbose)

    # Row-wise summary stats / top-k extreme columns (step 1.5) live in a sibling module; see apply_row_wise_steps.
    st.train, st.val, st.test, st._pre_row_wise_ncols = apply_row_wise_steps(st.train, st.val, st.test, config, verbose, out_row_wise_replay)
    st._row_wise_active = st.train.shape[1] != st._pre_row_wise_ncols

    config = _apply_preprocessing_clamp_config_and_seed(st, config)
    steps = _build_extension_steps(config, n_features=st.n_features, random_state=st._ext_random_state)
    if not steps:
        if st._pysr_transformer is not None or st.tfidf_pipes:
            # PySR / TF-IDF applied but no sklearn pipeline. Bundle so predict-time
            # replay sees the PySR transformer; legacy raw-dict shape is used only
            # when PySR is absent so untouched persisted artefacts keep loading.
            st.train, st.val, st.test = _with_passthrough((st.train, st.val, st.test), st._pre_filter, st._passthrough)
            if st._pysr_transformer is not None:
                return st.train, st.val, st.test, PreprocessingExtensionsBundle(
                    pysr=st._pysr_transformer, tfidf=st.tfidf_pipes or None, sklearn_pipe=None,
                )
            return st.train, st.val, st.test, st.tfidf_pipes
        if st._row_wise_active:
            # Row-wise summary-stats / extreme-columns steps added columns but no PySR / TF-IDF /
            # sklearn-bridge stage ran. Return the augmented ``train``/``val``/``test`` (NOT the
            # original ``train_df``/``val_df``/``test_df``) so the new columns survive -- the prior
            # early-return here unconditionally discarded them since it only checked for PySR/TF-IDF.
            st.train, st.val, st.test = _with_passthrough((st.train, st.val, st.test), st._pre_filter, st._passthrough)
            return st.train, st.val, st.test, None
        return train_df, val_df, test_df, None

    return _apply_preprocessing_fit_sklearn_bridge(st, steps, config, y_train, verbose)


def _apply_preprocessing_numeric_filter(st: _SimpleNamespace, verbose: int) -> None:
    """Set aside non-numeric columns, pin the numeric column set and drop all-null columns on ``st.train`` / ``st.val`` / ``st.test`` in place."""
    # Lazy cross-package import: ``mlframe.training.core`` imports this module, so a top-level import here would risk a cycle at module-load time.
    from mlframe.training.core.shared import elapsed_str as _elapsed_str
    # Numeric-only gate for the sklearn-bridge pipeline. The downstream extensions (scaler / kbins / polynomial / nonlinear / dim_reducer and the median-imputer in front) all reject object/string dtypes with errors that range from clear (``Cannot use median strategy with non-numeric data``) to opaque (``ValueError: The truth value of an array with more than one element is ambiguous`` from inside PolynomialFeatures or RobustScaler). The contract is "if you turn on the sklearn-bridge, your frame should be numeric". When non-numeric columns survived (unencoded cat_mid, embedding object dtypes that the upstream cat-encoder skipped, etc.), drop them here with a single-line WARN. Surfaced by 1M-harness seed=11.
    #
    # Note: the cat-encoder pre-pipeline normally runs BEFORE this function, so under standard configs this drop is a no-op. The gate exists to keep production callers + the 1M profiler harness robust against axis combinations where cat_encoding canonicalised to a path that bypassed the encoder.

    st.t0_numeric_filter = timer()
    # The non-numeric columns (categorical / text the models consume natively, e.g. CatBoost cat_features) are set ASIDE
    # here, not dropped: the numeric extension steps run on the rest and the aside columns are re-attached to every output
    # (``_with_passthrough``), and predict does the same (``_mlframe_passthrough_columns_`` on the fitted pipe). Dropping
    # them cost every suite whose default-on row-wise steps were active its categorical features, silently for CatBoost.
    st._pre_filter = (st.train, st.val, st.test)
    # Decide the kept-numeric column set ONCE on train, then pin val/test to the SAME list so a column that is numeric on train but object on val (or vice versa) can't silently diverge the per-split schema and break the downstream sklearn transform.
    st.train, st._dropped_train = _filter_to_numeric(st.train)
    st._kept_train = list(st.train.columns) if isinstance(st.train, pd.DataFrame) else None
    st.val, st._ = _filter_to_numeric(st.val, keep_cols=st._kept_train)
    st.test, st._ = _filter_to_numeric(st.test, keep_cols=st._kept_train)
    # Only categorical-like columns pass through (what the models consume natively as cat / text features); a timedelta,
    # datetime or other non-numeric leftover stays dropped, as no model in the suite takes it raw.
    st._pre_train = st._pre_filter[0]
    st._passthrough = [
        c for c in (st._dropped_train or [])
        if isinstance(st._pre_train, pd.DataFrame) and c in st._pre_train.columns
        and (pd.api.types.is_object_dtype(st._pre_train[c]) or pd.api.types.is_string_dtype(st._pre_train[c]) or isinstance(st._pre_train[c].dtype, pd.CategoricalDtype))
    ]
    if st._passthrough and verbose:
        logger.info(
            "apply_preprocessing_extensions: %d non-numeric column(s) bypass the numeric extension steps and pass through "
            "unchanged to the model: %s.", len(st._passthrough), st._passthrough[:8],
        )

    # All-null column filter. SimpleImputer(strategy="median") silently
    # drops columns with no observed values
    # (UserWarning: ``Skipping features without any observed values: ...``)
    # which silently shrinks n_features BELOW the dim_reducer's clamped
    # n_components. Surfaced by 1M-harness seed=99: PCA n_components
    # clamped from 10 -> 7 based on pre-imputer n_features=8, but
    # imputer then dropped x4 + x5 (both all-null in the synthetic
    # frame's missingness pattern), leaving 6 features, and PCA's
    # internal check raised n_components=7 vs n_features=6. Hoist the
    # all-null drop into our filter so the dim_n_components clamp can
    # see the post-imputation count up-front.
    st.test, st.train, st.val = _apply_preprocessin_see_post_imputation_count(st.train, st.val, st.test)
    if verbose:
        logger.info("    apply_preprocessing_extensions.numeric_filter_and_null_drop done in %s", _elapsed_str(st.t0_numeric_filter))


def _apply_preprocessing_clamp_config_and_seed(st: _SimpleNamespace, config: Any) -> Any:
    """Clamp the dim-reducer / polynomial settings to the post-filter frame and derive ``st._ext_random_state``; returns the adjusted config."""
    st.n_features = st.train.shape[1]
    # Dim-reducer n_components clamp. PCA / TruncatedSVD / KernelPCA / NMF
    # / FastICA / LDA etc. raise
    # ``ValueError: n_components=K must be between 0 and min(n_samples,
    # n_features)`` when the requested K exceeds the available feature
    # count. The numeric-only filter above can reduce n_features below
    # the user's configured dim_n_components (surfaced by 1M-harness
    # seed=99: PCA n_components=10 on a 9-feature frame after cat_low /
    # cat_mid were filtered). Clamp to min(n_features, n_samples,
    # dim_n_components) and emit a WARN; the user explicitly chose
    # dimensionality reduction, so silently dropping the step would be
    # worse than running it at a lower K.
    config = _apply_preprocessin_worse_than_running_lower(config, st.train, st.n_features)
    # iter-69 byte-aware polynomial auto-tune. ``memory_safety_max_features``
    # gates by column count alone; on wide post-onehot frames at degree=2
    # the column count stays under the cap but the dense
    # (n_samples, projected) float64 array exceeds available RAM
    # (iter-69 surfaced n=81000, projected=1711 -> 1.03 GiB allocation
    # MemoryError). When ``memory_safety_max_bytes`` is set, compute the
    # exact byte-cost via the same shape formula sklearn would use and
    # auto-tune the polynomial step downward (flip interaction_only ->
    # decrement degree -> skip) until the projected array fits.
    st._byte_cap = getattr(config, "memory_safety_max_bytes", None)
    config = _apply_preprocessin_decrement_degree_skip_until(config, st._byte_cap, st.train, st.n_features)

    # Thread the suite seed into RBFSampler / Nystroem / dim-reducer so their random projections are reproducible across reruns (was hardcoded 42).
    # random_seed=0 is a legitimate seed, not a sentinel -- an ``or`` here would silently rewrite it to 42.
    st._ext_seed_raw = getattr(config, "random_seed", None)
    st._ext_random_state = int(st._ext_seed_raw) if st._ext_seed_raw is not None else 42
    return config


def _apply_preprocessing_fit_sklearn_bridge(st: _SimpleNamespace, steps: list, config: Any, y_train: Any, verbose: int) -> tuple[Any, Any, Any, Any]:
    """Fit the sklearn bridge pipeline on train, transform val/test, re-attach passthrough columns and return ``(train, val, test, artefact)``."""
    from . import PreprocessingExtensionsBundle
    # Lazy cross-package import: ``mlframe.training.core`` imports this module, so a top-level import here would risk a cycle at module-load time.
    from mlframe.training.core.shared import elapsed_str as _elapsed_str
    from sklearn.pipeline import Pipeline as SkPipeline
    pipe = SkPipeline(steps=steps)
    st.t0 = timer()
    # LDA requires `y` during fit; forward y_train when provided.
    if y_train is not None:
        st.train_arr = pipe.fit_transform(st.train, y_train)
    else:
        st.train_arr = pipe.fit_transform(st.train)
    st.val_arr = pipe.transform(st.val) if st.val is not None and len(st.val) > 0 else None
    st.test_arr = pipe.transform(st.test) if st.test is not None and len(st.test) > 0 else None
    if verbose:
        logger.info("    apply_preprocessing_extensions.sklearn_bridge_pipeline done in %s", _elapsed_str(st.t0))

    # Preserve named-transformer output column names so downstream
    # diagnostics and feature-importance reports stay interpretable. Pre-fix
    # we relabelled every column to ``ext_<i>`` which collapsed all
    # provenance ("which scaler? which equation? which TF-IDF token?").
    # sklearn>=1.3 exposes ``get_feature_names_out``; fall back to
    # ``ext_<step>_<i>`` derived from the last step's name otherwise.
    _build_output_column_names = _apply_preprocessing__step2_ext_step_derived(pipe, steps)

    _to_df = _apply_preprocessing__step3_stage_recoverable_ext(_build_output_column_names, pipe, config)

    st.train_out = _to_df(st.train_arr, st.train)
    st.val_out = _to_df(st.val_arr, st.val)
    st.test_out = _to_df(st.test_arr, st.test)
    pipe._mlframe_passthrough_columns_ = st._passthrough  # predict re-attaches the same columns after the transform
    st.train_out, st.val_out, st.test_out = _with_passthrough((st.train_out, st.val_out, st.test_out), st._pre_filter, st._passthrough)
    # Two-level verbosity: caller-side ``verbose`` (function-level kill switch)
    # AND ``config.verbose_logging`` (per-config opt-out for this stage when
    # batching many folds whose output would drown the log). WARN paths above
    # (skipped_typo / split_mismatch) are intentionally NOT gated -- those are
    # configuration errors the user must see.
    if verbose and config.verbose_logging:
        elapsed = timer() - st.t0
        logger.info(
            "Applied preprocessing extensions (%d stages) -- train %s, %.2fs",
            len(steps), st.train_out.shape, elapsed,
        )
    # Bundle PySR transformer / TFIDF dict alongside the sklearn pipe so
    # predict-time replay can re-emit symbolic columns BEFORE the TF-IDF /
    # sklearn replay. Without the bundle, the persisted artefact dropped the
    # PySR step and predict frames silently lacked the pysr_* columns the
    # model was trained on.
    if st._pysr_transformer is not None or st.tfidf_pipes:
        return st.train_out, st.val_out, st.test_out, PreprocessingExtensionsBundle(
            pysr=st._pysr_transformer, tfidf=st.tfidf_pipes or None, sklearn_pipe=pipe,
        )
    return st.train_out, st.val_out, st.test_out, pipe


def _apply_preprocessing__step1_know_they_slow(_fallback_warned):
    """Step 1 of apply_preprocessing_extensions: lines starting at ``def _to_pandas(df):``."""
    def _to_pandas(df):
        """Convert a polars frame to pandas via the fast Arrow split-blocks bridge (preferring ``split_blocks=True`` for the ~32x throughput win), falling back to the slow ``df.to_pandas()`` consolidation copy (with a one-time WARN) only on polars < 0.20.4."""
        if df is None:
            return None
        if isinstance(df, pl.DataFrame):
            # ``use_pyarrow_extension_array=True`` and ``split_blocks=True`` are MUTUALLY EXCLUSIVE in polars 1.x because the extension-array path internally
            # passes ``split_blocks=False`` to pyarrow's ``to_pandas``, then user's explicit ``split_blocks=True`` produces a ``TypeError: got multiple values
            # for keyword argument 'split_blocks'`` — the prior code mis-classified that as "polars version too old" and dropped BOTH optimisations, losing the
            # 30x speedup AND the Arrow-backed dtypes. Modern polars (>=0.20.4) supports ``split_blocks`` via **kwargs; the user-visible warning was a false
            # positive. Strategy: prefer ``split_blocks=True`` (the 30x win), accept that pl.Enum / pl.Categorical materialise as pandas ``object`` (downstream
            # cat encoders already tolerate object-dtype string columns -- see the pandas-2.1+ ``is_string_dtype`` audit).
            try:
                return df.to_pandas(split_blocks=True, self_destruct=True)
            except TypeError as _err:
                if not _fallback_warned[0]:
                    logger.warning(
                        "polars.to_pandas(split_blocks=True, self_destruct=True) failed "
                        "with %s; falling back to bare .to_pandas() -- wide-frame "
                        "conversion will be ~30x slower. polars version=%s",
                        _err, pl.__version__,
                    )
                    _fallback_warned[0] = True
                return df.to_pandas()
        return df
    return _to_pandas


def _apply_preprocessing__step2_ext_step_derived(pipe, steps):
    """Step 2 of apply_preprocessing_extensions: lines starting at ``def _build_output_column_names(n_cols: int) -> list:``."""
    def _build_output_column_names(n_cols: int) -> list:
        """Named-transformer output column names for the fitted extension pipeline, preferring sklearn's ``get_feature_names_out()`` and falling back to ``ext_<last_step>_<i>`` when unavailable/mismatched (keeps stage provenance instead of opaque ``ext_<i>`` indices). The caller stamps the result on the pipeline as ``_mlframe_output_columns_``, so it is saved with the model: predict serves exactly these names and refuses an output of a different width rather than renaming positionally."""
        try:
            names = pipe.get_feature_names_out()
            if names is not None and len(names) == n_cols:
                return [str(n) for n in names]
        except (AttributeError, ValueError, NotImplementedError):
            pass
        # Fallback: tag with the final transformer's step name so at least
        # the stage is recoverable (e.g. ``ext_dim_reducer_3``).
        last_step_name = steps[-1][0] if steps else "ext"
        return [f"ext_{last_step_name}_{i}" for i in range(n_cols)]
    return _build_output_column_names


def _apply_preprocessing__step3_stage_recoverable_ext(_build_output_column_names, pipe, config):
    """Step 3 of apply_preprocessing_extensions: lines starting at ``def _to_df(arr, template):``."""
    def _to_df(arr, template):
        """Wrap the pipeline's transformed array back into a DataFrame matching ``template``'s index, using named columns from ``_build_output_column_names`` and preserving sparsity as a Sparse-dtype DataFrame when the array is still scipy-sparse."""
        if arr is None:
            return None
        # sklearn pipeline output may still be sparse if no dim_reducer was
        # configured (PCA/TruncatedSVD/etc densify; pass-through stages preserve
        # sparsity). Wrap into a Sparse-dtype DataFrame when keep-sparse is on.
        try:
            import scipy.sparse as _sp
            _is_sparse = _sp.issparse(arr)
        except ImportError:
            _is_sparse = False
        col_names = pipe._mlframe_output_columns_ = _build_output_column_names(arr.shape[1])  # stamped: predict serves exactly these names
        if _is_sparse:
            if bool(getattr(config, "tfidf_keep_sparse", True)):
                return sparse_df_from_spmatrix(
                    arr, col_names, getattr(template, "index", None),
                )
            arr = arr.toarray()
        # bench-attempt-rejected (2026-05-24): dtype/contiguity gate around this constructor (skip if C-contig + dtype-matched) measured 0.06 ms vs 0.06 ms
        # at N=100k D=50 across all three input shapes (float64 C-contig, float32 C-contig, float64 F-contig). Modern pandas block management makes the
        # constructor essentially free; gate adds branches without speedup.
        return pd.DataFrame(arr, columns=col_names, index=getattr(template, "index", None))
    return _to_df


def _apply_preprocessin_worse_than_running_lower(config, train, n_features):
    """Block of apply_preprocessing_extensions starting at ``if config.dim_reducer is not None and config.dim_n_components is not N``."""
    if config.dim_reducer is not None and config.dim_n_components is not None:
        n_samples = train.shape[0]
        _clamp_max = max(1, min(n_features - 1, n_samples - 1))
        if config.dim_n_components > _clamp_max:
            try:
                config = config.model_copy(update={"dim_n_components": _clamp_max})
            except AttributeError:
                # Older pydantic / plain-attribute fallback: deepcopy so nested mutable config fields aren't aliased back to the caller's object.
                import copy as _copy
                config = _copy.deepcopy(config)
                config.dim_n_components = _clamp_max
            logger.warning(
                "apply_preprocessing_extensions: clamped dim_n_components "
                "from user-requested value to %d (= min(n_features-1=%d, "
                "n_samples-1=%d)) so the %s reducer's n_components stays "
                "within the sklearn-required (0, min(n_samples, n_features)) "
                "range. Increase the upstream feature count or drop the "
                "dim_reducer if you need K=%d.",
                _clamp_max, n_features - 1, n_samples - 1,
                config.dim_reducer, _clamp_max,
            )
    return config


def _apply_preprocessin_per_split_recompute_could(_keep_polars_cols, train_df, val_df, test_df, verbose):
    """Block of apply_preprocessing_extensions starting at ``if _keep_polars_cols is not None:``."""
    if _keep_polars_cols is not None:
        _n_skipped = train_df.width - len(_keep_polars_cols)
        if _n_skipped > 0:

            def _preselect(_df):
                """Select the train-pinned relevant columns from a polars split before the pandas bridge."""
                if pl is None or not isinstance(_df, pl.DataFrame):
                    return _df
                return _df.select([c for c in _keep_polars_cols if c in _df.columns])

            train_df, val_df, test_df = _preselect(train_df), _preselect(val_df), _preselect(test_df)
            if verbose:
                logger.info(
                    "    apply_preprocessing_extensions: skipping polars->pandas conversion of %d column(s) "
                    "no extension stage reads (non-numeric and not a tfidf_column); they would be dropped "
                    "by the numeric gate below regardless.",
                    _n_skipped,
                )
    return test_df, train_df, val_df


def _apply_preprocessin_scaling_polynomial_expansion_etc(config, train, val, test, y_train, verbose, out_pysr_equations, _pysr_transformer_holder):
    """Block of apply_preprocessing_extensions starting at ``if getattr(config, "pysr_enabled", False):``."""
    from mlframe.training.core.shared import elapsed_str as _elapsed_str

    if getattr(config, "pysr_enabled", False):
        t0_pysr = timer()
        # _apply_pysr_fe mutates train/val/test in place; its return value
        # (the new column names) is intentionally discarded here. The fitted
        # PySRTransformer is captured via the out_transformer holder so the
        # caller can persist it in extensions_pipeline for predict-time replay.
        _apply_pysr_fe(
            train_df=train, val_df=val, test_df=test,
            y_train=y_train,
            config=config,
            verbose=verbose,
            out_equations=out_pysr_equations,
            out_transformer=_pysr_transformer_holder,
        )
        if verbose:
            logger.info("    apply_preprocessing_extensions.pysr_fe done in %s", _elapsed_str(t0_pysr))


def _apply_preprocessin_aligned_user_typo_typo(config, train, val, test, tfidf_pipes, verbose):
    """Block of apply_preprocessing_extensions starting at ``if config.tfidf_columns:``."""
    from mlframe.training.core.shared import elapsed_str as _elapsed_str

    if config.tfidf_columns:
        t0_tfidf = timer()
        from sklearn.feature_extraction.text import TfidfVectorizer

        # Precompute where each tfidf column lives.
        train_has = set(train.columns)
        val_has = set(val.columns) if val is not None else None
        test_has = set(test.columns) if test is not None else None
        usable_cols, skipped_typo, skipped_split_mismatch = [], [], []
        for col in config.tfidf_columns:
            if col not in train_has:
                skipped_typo.append(col)
                continue
            # If val/test exist and one of them lacks the column, we can't
            # produce aligned TF-IDF features across splits. Skip the col
            # entirely rather than silently diverge.
            if val is not None and val_has is not None and col not in val_has:
                skipped_split_mismatch.append((col, "val"))
                continue
            if test is not None and test_has is not None and col not in test_has:
                skipped_split_mismatch.append((col, "test"))
                continue
            usable_cols.append(col)

        if skipped_typo:
            logger.warning(
                "TF-IDF: %d column(s) listed in config.tfidf_columns not found "
                "in train DataFrame: %s. Possibly a typo in config vs the "
                "upstream feature-extraction schema.",
                len(skipped_typo), skipped_typo,
            )
        if skipped_split_mismatch:
            logger.warning(
                "TF-IDF: %d column(s) present in train but missing from a "
                "non-train split (val/test) -- skipping entirely to keep "
                "splits column-aligned for downstream sklearn transforms: "
                "%s. If these columns should be universally present, fix "
                "the upstream split so all three frames share the schema.",
                len(skipped_split_mismatch), skipped_split_mismatch,
            )

        # When ``tfidf_keep_sparse=True`` (default), the per-column TF-IDF
        # csr_matrix is wrapped as a pandas Sparse DataFrame; downstream
        # sparse-aware backends extract csr without densifying. At
        # ``max_features=5000`` on 1M rows this is ~40 GB dense vs ~hundreds
        # of MB sparse. When False, retain the legacy ``.toarray()`` path.
        _keep_sparse = bool(getattr(config, "tfidf_keep_sparse", True))

        def _spmatrix_to_df(spmat, columns, index):
            """Return a DataFrame whose ``columns`` are sparse-dtype when
            ``_keep_sparse`` is on, dense otherwise. Sparse-dtype DataFrames
            keep ``.columns`` and ``.index`` semantics; consumers densify
            implicitly via ``.to_numpy()``."""
            if _keep_sparse:
                return sparse_df_from_spmatrix(spmat, columns, index)
            return pd.DataFrame(spmat.toarray(), columns=columns, index=index)

        for col in usable_cols:
            vec = TfidfVectorizer(
                max_features=config.tfidf_max_features,
                ngram_range=tuple(config.tfidf_ngram_range),
            )
            # bench-attempt-rejected (_benchmarks/bench_tfidf_input_path.py): feeding the Series directly or .to_numpy(object, na_value="") instead of .values is within ~1% (noise) at n=5k/50k; .values stays.
            train_text = train[col].fillna("").astype(str).values
            tfidf_train = vec.fit_transform(train_text)
            tfidf_pipes[col] = vec
            new_cols = [f"{col}__tfidf_{i}" for i in range(tfidf_train.shape[1])]
            tfidf_train_df = _spmatrix_to_df(tfidf_train, columns=new_cols, index=train.index)
            train = train.drop(columns=[col]).join(tfidf_train_df)
            for split_name, split_df in (("val", val), ("test", test)):
                if split_df is not None:
                    # Column presence was verified above in `usable_cols`
                    # filtering; this branch is now guaranteed safe.
                    text_arr = split_df[col].fillna("").astype(str).values
                    tfidf_sparse = vec.transform(text_arr)
                    new_split_df = _spmatrix_to_df(tfidf_sparse, columns=new_cols, index=split_df.index)
                    if split_name == "val":
                        val = split_df.drop(columns=[col]).join(new_split_df)
                    else:
                        test = split_df.drop(columns=[col]).join(new_split_df)
        if verbose:
            logger.info("    apply_preprocessing_extensions.tfidf done in %s", _elapsed_str(t0_tfidf))
    return test, train, val


def _apply_preprocessin_see_post_imputation_count(train, val, test):
    """Block of apply_preprocessing_extensions starting at ``if isinstance(train, pd.DataFrame) and train.shape[1] > 0:``."""
    if isinstance(train, pd.DataFrame) and train.shape[1] > 0:
        _all_null_cols = [c for c in train.columns if train[c].isna().all()]
        if _all_null_cols:
            train = train.drop(columns=_all_null_cols)
            if isinstance(val, pd.DataFrame):
                val = val.drop(columns=[c for c in _all_null_cols if c in val.columns])
            if isinstance(test, pd.DataFrame):
                test = test.drop(columns=[c for c in _all_null_cols if c in test.columns])
            logger.warning(
                "apply_preprocessing_extensions: dropped %d all-null "
                "column(s) before the sklearn-bridge pipeline "
                "(SimpleImputer median strategy would silently drop them "
                "and shrink the post-imputer n_features below the "
                "dim_reducer's n_components clamp, causing a downstream "
                "PCA / TruncatedSVD / FastICA ValueError): %s.",
                len(_all_null_cols), _all_null_cols[:8],
            )
    return test, train, val


def _apply_preprocessin_decrement_degree_skip_until(config, _byte_cap, train, n_features):
    """Block of apply_preprocessing_extensions starting at ``if (``."""
    if (
        config.polynomial_degree is not None
        and config.polynomial_degree > 0
        and _byte_cap not in (None, 0)
        and isinstance(train, pd.DataFrame)
        and train.shape[0] > 0
        and n_features > 0
    ):
        assert _byte_cap is not None  # guaranteed by the ``_byte_cap not in (None, 0)`` check above
        from mlframe.training.feature_handling.shared import projected_output_cols as _projected_output_cols
        _n_samples = train.shape[0]
        _eff_degree = int(config.polynomial_degree)
        _eff_interaction = bool(config.polynomial_interaction_only)
        _eff_skip = False

        def _proj_bytes(_d: int, _io: bool) -> int:
            """Projected byte size of the polynomial-expansion output at degree ``_d`` / interaction-only ``_io``, used to auto-downgrade the config to fit under ``_byte_cap``."""
            _p = _projected_output_cols(n_features, _d, _io)
            return int(_n_samples) * int(_p) * 8

        _bytes = _proj_bytes(_eff_degree, _eff_interaction)
        if _bytes > _byte_cap and not _eff_interaction:
            logger.warning(
                "apply_preprocessing_extensions: polynomial output would "
                "allocate %.2f MiB at n_samples=%d * projected=%d * 8 bytes; "
                "cap=%.2f MiB. Flipping polynomial_interaction_only=True "
                "to drop pure-power terms.",
                _bytes / (1024 * 1024), _n_samples,
                _projected_output_cols(n_features, _eff_degree, _eff_interaction),
                _byte_cap / (1024 * 1024),
            )
            _eff_interaction = True
            _bytes = _proj_bytes(_eff_degree, _eff_interaction)
        while _bytes > _byte_cap and _eff_degree > 1:
            log_throttle(
                logger,
                "pipeline_extensions_polynomial_degree_decrement",
                logging.WARNING,
                "apply_preprocessing_extensions: polynomial output still "
                "%.2f MiB > cap %.2f MiB at degree=%d, interaction_only=%s; "
                "decrementing degree -> %d.",
                _bytes / (1024 * 1024), _byte_cap / (1024 * 1024),
                _eff_degree, _eff_interaction, _eff_degree - 1,
            )
            _eff_degree -= 1
            _bytes = _proj_bytes(_eff_degree, _eff_interaction)
        if _bytes > _byte_cap:
            logger.warning(
                "apply_preprocessing_extensions: polynomial output still "
                "%.2f MiB > cap %.2f MiB even at degree=1; skipping the "
                "polynomial step entirely.",
                _bytes / (1024 * 1024), _byte_cap / (1024 * 1024),
            )
            _eff_skip = True
        if _eff_skip or _eff_degree != int(config.polynomial_degree) or _eff_interaction != bool(config.polynomial_interaction_only):
            try:
                _new_deg = None if _eff_skip else _eff_degree
                config = config.model_copy(update={
                    "polynomial_degree": _new_deg,
                    "polynomial_interaction_only": _eff_interaction,
                })
            except AttributeError:
                import copy as _copy
                config = _copy.deepcopy(config)
                config.polynomial_degree = None if _eff_skip else _eff_degree
                config.polynomial_interaction_only = _eff_interaction
    return config
