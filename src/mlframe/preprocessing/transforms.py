"""DataFrame preprocessing transforms for CatBoost/XGBoost fit compatibility, and eval-set/val-split fit-param packing."""
from __future__ import annotations

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------

from typing import Any, Optional, Sequence

from mlframe.config import XGBOOST_MODEL_TYPES, LGBM_MODEL_TYPES, CATBOOST_MODEL_TYPES

import numpy as np, pandas as pd
from pyutilz.system import tqdmu


def _get_polars():
    """Lazy polars import — heavy native deps, not every caller needs it."""
    import polars as pl
    return pl


def prepare_df_for_catboost(
    df: Any,  # pd.DataFrame or polars.DataFrame; branches on is_polars below
    columns_to_drop: Optional[Sequence] = None,
    text_features: Optional[Sequence] = None,
    cat_features: Optional[list] = None,
    na_filler: str = "",
    ensure_categorical: bool = True,
    verbose: bool = False,
    skipped_columns: Optional[list] = None,
) -> Any:
    """
    Catboost needs NAs in cat features replaced by a string value.
    Possibly extends cat_features list.
    ensure_categorical:bool=True makes further processing also suitable for xgboost.
    Works with both pandas and polars DataFrames. Always use the return value.

    Mutation contract: a pandas ``df`` is modified IN PLACE (frames can be 100+ GB, so it is never copied) unless ``columns_to_drop`` forces a new frame, and
    ``cat_features`` is an out-parameter that gains every categorical column detected here. A polars null-bearing integer or boolean column is widened to float only
    to clear its nulls, so the dtype of such a column can differ between a frame with nulls and one without; CatBoost converts all numeric columns to float32
    internally, so that does not change what it sees.

    A cast/conversion failure on an individual column (caught and logged internally) leaves that column untouched
    rather than aborting the whole call. Pass a list via ``skipped_columns`` to have every such column name appended
    to it, so callers can detect "N columns silently left unprocessed" beyond grepping the log.
    """
    # Avoid the classic mutable-default-argument bug: a list literal in the
    # signature is shared across calls, so every .append() leaked across
    # invocations. Accept None and normalize here.
    if columns_to_drop is None:
        columns_to_drop = []
    if cat_features is None:
        cat_features = []

    try:
        pl = _get_polars()
        is_polars = isinstance(df, pl.DataFrame)
    except ImportError:
        pl = None
        is_polars = False

    if text_features is None:
        text_features = []

    if columns_to_drop:
        if is_polars:
            df = df.drop([c for c in columns_to_drop if c in df.columns])
        else:
            # Don't mutate the caller's DataFrame in place: the docstring
            # already promises ``Always use the return value``, and an
            # ``inplace=True`` drop on a slice/view raises
            # ``SettingWithCopyWarning``. Drop+rebind is identical from
            # the caller's perspective (they consume the return) and
            # avoids the noise.
            df = df.drop(columns=[c for c in columns_to_drop if c in df.columns])

    cols_ordered, cols = list(df.columns), set(df.columns)  # iterate the ordered list: a set's order is per-process

    df = _prepare_polars_for_catboost(is_polars, text_features, cols, df, pl, na_filler, cols_ordered, cat_features, verbose, ensure_categorical, skipped_columns)

    return df


def _polars_categorical_exprs(df, cols_ordered, cat_features, na_filler, verbose, ensure_categorical, skipped_columns, pl):
    """Polars expressions that null-fill and re-cast the categorical features for CatBoost, appending any newly detected categorical to ``cat_features``."""
    cat_exprs = []
    for var in tqdmu(cols_ordered, desc="Processing categorical features for CatBoost...", leave=False):
        dtype = df[var].dtype
        is_cat = dtype == pl.Categorical or isinstance(dtype, pl.Enum)
        if is_cat:
            if df[var].is_null().any():
                if isinstance(dtype, pl.Enum):
                    # Preserve the per-Series Enum domain by re-casting back into the SAME Enum after the str-roundtrip.
                    _enum_dom = list(dtype.categories.to_list()) if hasattr(dtype.categories, "to_list") else list(dtype.categories)
                    if na_filler not in _enum_dom:
                        _enum_dom = [*_enum_dom, na_filler]
                    cat_exprs.append(pl.col(var).cast(pl.String).fill_null(na_filler).cast(pl.Enum(_enum_dom)))
                else:
                    log_throttle(
                        logger, "catboost_prep_bare_categorical_recast", logging.WARNING,
                        "prepare_df_for_catboost: bare pl.Categorical re-cast for null-fill on %r (widens global string cache). Prefer pl.Enum upstream.", var,
                    )
                    cat_exprs.append(pl.col(var).cast(pl.String).fill_null(na_filler).cast(pl.Categorical))
            if var not in cat_features:
                if verbose:
                    logger.info("%s appended to cat_features", var)
                cat_features.append(var)
        elif var in cat_features:
            expr = pl.col(var)
            if df[var].is_null().any():
                expr = expr.fill_null(na_filler)
            if ensure_categorical:
                try:
                    log_throttle(
                        logger, "catboost_prep_bare_categorical_cast", logging.WARNING,
                        "prepare_df_for_catboost: bare pl.Categorical cast for %r (widens global string cache). Prefer pl.Enum upstream.", var,
                    )
                    # Via String: a direct integer/boolean -> Categorical cast is rejected, and only at execution time (36-F3).
                    expr = expr.cast(pl.String).cast(pl.Categorical)
                except Exception:
                    log_throttle(logger, "catboost_prep_polars_categorical_convert_failed", logging.WARNING, "Could not convert column %s to categorical.", var)
                    if skipped_columns is not None:
                        skipped_columns.append(var)
                    expr = None
            if expr is not None:
                cat_exprs.append(expr)
    return cat_exprs


def _prepare_polars_for_catboost(is_polars, text_features, cols, df, pl, na_filler, cols_ordered, cat_features, verbose, ensure_categorical, skipped_columns):
    """Prepare a polars frame for CatBoost."""
    if is_polars:
        # Text features: fill nulls
        text_exprs = [
            pl.col(var).fill_null(na_filler)
            for var in tqdmu(text_features, desc="Processing textual features for CatBoost...", leave=False)
            if var in cols and df[var].is_null().any()
        ]
        if text_exprs:
            df = df.with_columns(text_exprs)

        # Cast nullable integer/boolean columns to Float* so that to_pandas() produces
        # numpy floats with np.nan instead of nullable Int*/boolean with pd.NA, which
        # CatBoost cannot handle. Preserve precision — Int8/16/32 and Boolean fit
        # exactly into Float32, only Int64/UInt64 need Float64 to avoid silent loss
        # beyond ~2**24.
        _INT_BOOL_TO_F32 = (pl.Int8, pl.Int16, pl.Int32, pl.UInt8, pl.UInt16, pl.UInt32, pl.Boolean)
        _INT_TO_F64 = (pl.Int64, pl.UInt64)
        numeric_exprs: list[Any] = []
        _scan_column_dtypes_for_catboost(cols_ordered, cat_features, text_features, df, _INT_BOOL_TO_F32, numeric_exprs, pl, _INT_TO_F64)
        if numeric_exprs:
            df = df.with_columns(numeric_exprs)

        # Categorical features. Two bare ``pl.Categorical`` casts below remain because this helper
        # has no Enum-domain context (caller path: CB inference / standalone use); warn-once so the
        # operator notices the global-string-cache widening and threads enum domains via the suite
        # train path instead (see _phase_polars_fixes.apply_polars_categorical_fixes).
        cat_exprs = _polars_categorical_exprs(df, cols_ordered, cat_features, na_filler, verbose, ensure_categorical, skipped_columns, pl)
        if cat_exprs:
            df = df.with_columns(cat_exprs)
    else:
        for var in tqdmu(text_features, desc="Processing textual features for CatBoost...", leave=False):
            if var in cols:
                if df[var].isna().any():
                    df[var] = df[var].fillna(na_filler)

        # Columns declared as text_features must bypass the cat-preparation
        # path entirely. Without this skip, a text column that happens to
        # carry a pd.Categorical dtype (e.g. auto-promoted from cat to text,
        # then converted from Polars Categorical to pandas) triggers the
        # O(n_rows) astype(str).astype("category") rebuild below — which on
        # a high-cardinality text blob (81k unique values over 810k rows)
        # takes minutes per column and was the root of a hang observed
        # in the CB pandas fallback path.
        text_feature_set = set(text_features or [])
        _prepare_pandas_categoricals_for_catboost(cols_ordered, text_feature_set, df, na_filler, cat_features, verbose, ensure_categorical, skipped_columns)
    return df


def _scan_column_dtypes_for_catboost(cols_ordered, cat_features, text_features, df, _INT_BOOL_TO_F32, numeric_exprs, pl, _INT_TO_F64):
    """Scan the column dtypes that decide the CatBoost preparation."""
    for var in cols_ordered:
        if var not in cat_features and var not in text_features:
            dtype = df[var].dtype
            # Gate on the (free) dtype-membership lookup BEFORE the full-column is_null().any() scan: a Float32/Float64 column (the
            # common 10M ML-feature case) is never cast here regardless of null status, so scanning its nulls first only to discard
            # the result is pure waste. Only the castable nullable-int/bool columns need the scan.
            if dtype in _INT_BOOL_TO_F32:
                if df[var].is_null().any():
                    numeric_exprs.append(pl.col(var).cast(pl.Float32))
            elif dtype in _INT_TO_F64:
                if df[var].is_null().any():
                    numeric_exprs.append(pl.col(var).cast(pl.Float64))


def _prepare_pandas_categoricals_for_catboost(cols_ordered, text_feature_set, df, na_filler, cat_features, verbose, ensure_categorical, skipped_columns):
    """Prepare the categorical columns of a pandas frame for CatBoost."""
    for var in tqdmu(cols_ordered, desc="Processing categorical features for CatBoost...", leave=False):
        if var in text_feature_set:
            continue
        if isinstance(df[var].dtype, pd.CategoricalDtype):
            if df[var].isna().any():
                _fill_categorical_nans(df, var, na_filler)
            if var not in cat_features:
                if verbose:
                    logger.info("%s appended to cat_features", var)
                cat_features.append(var)
        else:
            if var in cat_features:
                if df[var].isna().any():
                    df[var] = df[var].fillna(na_filler)
                if ensure_categorical:
                    try:
                        df[var] = df[var].astype("category")
                    except Exception:
                        log_throttle(logger, "catboost_prep_pandas_categorical_convert_failed", logging.WARNING, "Could not convert column %s to categorical.", var)
                        if skipped_columns is not None:
                            skipped_columns.append(var)
            elif pd.api.types.is_extension_array_dtype(df[var].dtype):
                _clear_extension_na(df, var, skipped_columns)


def _fill_categorical_nans(df: pd.DataFrame, var: str, na_filler: Any) -> None:
    """Fill NaN in a categorical column by extending its categories, without materialising them as strings."""
    # CRITICAL: never do ``astype(str)`` on a Categorical to
    # fill NaN. pandas materializes ``categories._values`` as
    # a fixed-width Unicode array sized by
    # ``len(categories) × max_str_len × 4``. On columns where
    # Polars passed through an untrimmed global string-pool
    # dictionary (3.3M unique categories, 6133-char longest
    # string seen in prod), that's a 75+ GiB
    # allocation → MemoryError.
    #
    # Instead, operate on the integer codes: add ``na_filler``
    # to the category list (O(1) dict growth) and fillna
    # (O(n_rows) code update, no string materialization).
    cats = df[var].cat.categories
    if na_filler not in cats:
        df[var] = df[var].cat.add_categories([na_filler])
    df[var] = df[var].fillna(na_filler)


def _clear_extension_na(df: pd.DataFrame, var: str, skipped_columns: Optional[list]) -> None:
    """Convert a nullable extension column to numpy floats so pd.NA becomes np.nan, which CatBoost accepts."""
    # Nullable extension dtypes (Int64, Float64, boolean, etc.) use pd.NA,
    # which CatBoost cannot handle — convert to numpy floats so pd.NA → np.nan.
    # Preserve precision: Float32Dtype must stay float32 (callers explicitly
    # chose narrow precision for memory/GPU); Int8/16/32 and Boolean fit
    # exactly into float32, only Int64/UInt64/Float64 need float64.
    try:
        src = df[var].dtype
        target: type
        if isinstance(src, pd.Float32Dtype):
            target = np.float32
        elif isinstance(src, pd.Float64Dtype):
            target = np.float64
        elif isinstance(src, (pd.Int8Dtype, pd.Int16Dtype, pd.Int32Dtype, pd.UInt8Dtype, pd.UInt16Dtype, pd.UInt32Dtype, pd.BooleanDtype)):
            target = np.float32
        else:
            # Int64 / UInt64 / unknown extension: widen to float64.
            target = np.float64
        df[var] = df[var].astype(target)
    except Exception as _e_cast:
        # Sibling branch at L179 logs WARN; this pd.NA-clearing
        # branch was added later WITHOUT a log. Silent failure
        # here leaves the nullable extension dtype intact, then
        # CatBoost crashes downstream on pd.NA -- the exact
        # corruption this code targets to PREVENT.
        log_throttle(
            logger, "catboost_prep_extension_dtype_convert_failed", logging.WARNING,
            "Could not convert extension-dtype column %s "
            "(dtype=%s, target=%s) for CatBoost: %s. "
            "Column still carries pd.NA which CatBoost cannot "
            "handle - downstream fit/predict will fail loudly.",
            var, df[var].dtype, target, _e_cast,
        )
        if skipped_columns is not None:
            skipped_columns.append(var)


def prepare_df_for_xgboost(
    df: pd.DataFrame,
    cat_features: Optional[Sequence] = None,
    ensure_categorical: bool = True,
    inplace: bool = False,
    category_domains: Optional[dict] = None,
    out_category_domains: Optional[dict] = None,
) -> pd.DataFrame:
    """Ensure categorical columns are pd.CategoricalDtype for XGBoost.

    Contract:
      - Input must be a pandas DataFrame. Polars is NOT accepted; caller
        must convert first (use ``get_pandas_view_of_polars_df``).
      - Non-mutating by default (``inplace=False``), mirroring
        ``prepare_df_for_catboost`` ("Always use the return value"): the
        caller's ``df`` and ``cat_features`` are left untouched and the
        augmented values are handed back via the return value. The dtype
        casts are applied through ``df.assign`` (a new frame that shares the
        unchanged columns -- no full-data copy, safe on large frames).
      - ``inplace=True`` restores the legacy behaviour: ``df`` dtype casts
        and ``cat_features`` appends happen in place on the caller's objects.
      - ``cat_features=None`` is accepted (coerced to empty list).

    Args:
        df: pandas DataFrame (polars is rejected with a clear TypeError).
        cat_features: List of known categorical column names. Auto-detected
            pd.CategoricalDtype columns are appended (to a local copy when
            ``inplace=False``, to the caller's list when ``inplace=True``).
        ensure_categorical: If True, cast any column in cat_features that
            isn't yet pd.CategoricalDtype to ``category`` dtype.
        inplace: When True, mutate the caller's ``df`` / ``cat_features`` in
            place (legacy). Default False = leave the caller's objects alone.
        category_domains: ``{column: [categories, ...]}`` fixed at fit time. XGBoost splits on the category CODES,
            and a bare ``astype("category")`` derives them from each frame's own value set: ``['a','b','c']`` codes
            ``c`` as 2 while ``['a','c']`` codes it as 1, so a model fitted on the first frame read the second one's
            ``c`` as its ``b``. Pass the training frame's domains here for every later frame; a value outside the
            domain becomes missing rather than silently taking another category's code.
        out_category_domains: When given (a dict), receives the domain actually used for each categorical column,
            so the training call can hand exactly these to every later call.

    Returns:
        The (possibly new) DataFrame with categorical dtypes ensured. Use the
        return value; with ``inplace=False`` the input ``df`` is unchanged.

    Raises:
        TypeError: if ``df`` is a Polars DataFrame or Series.
    """
    try:
        pl = _get_polars()
        is_polars_df = isinstance(df, (pl.DataFrame, pl.Series))
    except ImportError:
        is_polars_df = False
    if is_polars_df:
        raise TypeError(f"prepare_df_for_xgboost requires a pandas DataFrame, got " f"{type(df).__name__}. Convert via get_pandas_view_of_polars_df() first.")
    cat_features_l: list
    if cat_features is None:
        cat_features_l = []
    else:
        # inplace=True keeps the legacy contract (the caller's own list is appended to); otherwise work on a copy of the names list.
        cat_features_l = cat_features if inplace else list(cat_features)  # type: ignore[assignment]
    casts: dict = {}
    for var in tqdmu(list(df.columns), desc="Processing categorical features for XGBoost...", leave=False):
        domain = (category_domains or {}).get(var)
        is_categorical = isinstance(df[var].dtype, pd.CategoricalDtype)
        if is_categorical and var not in cat_features_l:
            logger.info("%s appended to cat_features", var)
            cat_features_l.append(var)
        if var not in cat_features_l:
            continue
        new_col = None
        if domain is not None:
            # Re-code against the fit-time domain, even when the column already is categorical: its own categories
            # may be ordered or populated differently, which is exactly what moves the codes. ``set_categories`` for an
            # existing categorical: pandas treats two UNORDERED dtypes with the same category set as equal, so an
            # ``astype`` to the domain's dtype is a silent no-op that keeps the old codes.
            if is_categorical:
                new_col = df[var].cat.set_categories(list(domain))
            else:
                new_col = df[var].astype(pd.CategoricalDtype(categories=list(domain)))
        elif not is_categorical and ensure_categorical:
            new_col = df[var].astype("category")
        if new_col is not None:
            if inplace:
                df[var] = new_col
            else:
                casts[var] = new_col
        if out_category_domains is not None:
            final = new_col if new_col is not None else df[var]
            if isinstance(final.dtype, pd.CategoricalDtype):
                out_category_domains[var] = list(final.cat.categories)
    if not inplace and casts:
        # ``assign`` returns a new frame sharing the untouched columns; only the recast columns are new arrays,
        # so the caller's ``df`` keeps its original dtypes and peak RAM stays at O(recast columns), not O(full frame).
        df = df.assign(**casts)
    return df


def pack_val_set_into_fit_params(model: Any, X_val: pd.DataFrame, y_val: pd.DataFrame, early_stopping_rounds: int, cat_features: Optional[list] = None) -> dict:
    """Crafts fit params with early stopping tailored to particular model type.

    Side effect (documented, 26-F19): for XGBoost models this calls ``model.set_params(early_stopping_rounds=...)`` on the
    model passed in, because XGBoost takes early stopping as a constructor parameter, not a fit argument. A model reused
    elsewhere therefore keeps that early-stopping setting. Pass a fresh estimator if that matters.
    """

    model_type_name = type(model).__name__
    fit_params: dict = {}

    if model_type_name in XGBOOST_MODEL_TYPES:
        model.set_params(early_stopping_rounds=early_stopping_rounds)
        fit_params["eval_set"] = ((X_val, y_val),)
    elif model_type_name in LGBM_MODEL_TYPES:
        import lightgbm as lgb

        fit_params["callbacks"] = [lgb.early_stopping(stopping_rounds=early_stopping_rounds)]
        fit_params["eval_set"] = (X_val, y_val)
    elif model_type_name in CATBOOST_MODEL_TYPES:
        fit_params["use_best_model"] = True
        fit_params["eval_set"] = X_val, y_val
        fit_params["early_stopping_rounds"] = early_stopping_rounds
        if cat_features:
            fit_params["cat_features"] = cat_features
    else:
        raise ValueError(f"eval_set params not known for estimator type: {model}")

    return fit_params


__all__ = ["prepare_df_for_catboost", "prepare_df_for_xgboost", "pack_val_set_into_fit_params"]
