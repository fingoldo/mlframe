"""NaN-in-X handling for ``RFECV.fit``, mirroring MRMR's native-NaN contract.

Ordinary tabular data carries NaN, and the sklearn linear cores that drive RFECV by default
(``LogisticRegression`` / ``Ridge``) raise ``ValueError: Input X contains NaN`` from ``validate_data``.
MRMR ingests NaN natively (separate-bin MI + the Layer-37 ``is_missing__{col}`` emitter); RFECV used to
hard-crash. ``nan_in_X_policy`` closes that gap with a graceful default:

* ``"impute"`` (default): median-impute NaN per column at fit entry so the linear core no longer crashes.
  When the core estimator NATIVELY tolerates NaN (HistGradientBoosting / CatBoost / LightGBM / XGBoost),
  imputation is skipped and NaN passes through untouched. Optionally emits ``is_missing__{col}`` indicator
  columns (``nan_indicator_cols=``) so an MNAR signal carried by the missingness pattern stays capturable,
  matching MRMR's Layer-37 path (which is itself opt-in, so the indicators here default OFF for parity).
* ``"raise"``: preserve the strict legacy crash (benchmarks / replay).

RAM-safety: the median-impute mutates a LOCAL working frame that RFECV already owns (the sanitised copy
produced by ``_sanitize_X_inputs``), never the caller's frame. On a NaN-free frame the impute path is a
no-op (the per-column NaN scan short-circuits), so non-NaN selection is byte-identical to before.
"""
from __future__ import annotations

import logging
from typing import Union

import numpy as np
import pandas as pd

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger("mlframe.feature_selection.wrappers.rfecv")

# Estimators that natively handle NaN but may not advertise the sklearn ``allow_nan`` input tag reliably
# (third-party gradient boosters). Matched by class name so we don't import the optional packages here.
_NATIVE_NAN_ESTIMATOR_NAMES = frozenset({
    "HistGradientBoostingClassifier",
    "HistGradientBoostingRegressor",
    "CatBoostClassifier",
    "CatBoostRegressor",
    "LGBMClassifier",
    "LGBMRegressor",
    "XGBClassifier",
    "XGBRegressor",
})

INDICATOR_PREFIX = "is_missing__"


def _array_has_nan(X) -> bool:
    """True iff the array-like ``X`` holds a NaN; an input that cannot be coerced to an array, or an integer/bool/string one, holds none."""
    try:
        arr = np.asarray(X)
    except (TypeError, ValueError):  # best-effort: an uncoercible input holds no detectable NaN; the estimator's own validation rejects it later
        return False
    if arr.dtype.kind in "fc":
        return bool(np.isnan(arr).any())
    if arr.dtype.kind == "O":
        # Object-dtype ndarrays can hold embedded ``float('nan')``; np.isnan rejects object dtype, so coerce to float
        # (non-numeric -> not NaN, harmless here) and scan. Integer kinds can't hold NaN.
        return _object_array_has_nan(arr)
    return False


def _object_array_has_nan(arr: np.ndarray) -> bool:
    """True iff an object-dtype array holds a NaN once coerced to float; non-numeric content cannot be coerced and so holds none."""
    try:
        return bool(np.isnan(arr.astype(float, copy=False)).any())
    except (TypeError, ValueError):  # best-effort: non-numeric object content cannot hold a float NaN
        return False


def _estimator_tolerates_nan(estimator) -> bool:
    """True iff ``estimator`` can be fit on X containing NaN without raising.

    Detection order: the sklearn ``__sklearn_tags__().input_tags.allow_nan`` flag (canonical for sklearn
    estimators), then a known-name allowlist for third-party boosters that handle NaN but may not expose
    the tag. A Pipeline delegates to its final step. On any introspection failure, return False so the
    safe (impute) path runs.
    """
    if estimator is None:
        return False
    try:
        from sklearn.pipeline import Pipeline

        if isinstance(estimator, Pipeline) and estimator.steps:
            estimator = estimator.steps[-1][1]
    except Exception as e:  # nosec B110 - optional dependency import guard
        logger.debug("Pipeline final-step resolution failed, using estimator as-is: %s", e)
    try:
        tags = estimator.__sklearn_tags__()
        allow = getattr(getattr(tags, "input_tags", None), "allow_nan", None)
        if allow is True:
            return True
    except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
        logger.debug("suppressed: %s", e)
        pass
    return type(estimator).__name__ in _NATIVE_NAN_ESTIMATOR_NAMES


def _any_core_tolerates_nan(self) -> bool:
    """True iff EVERY configured core estimator tolerates NaN (so we can safely skip imputation).

    Conservative on the multi-estimator path: if any one core would crash on NaN, we impute for all of
    them (a single shared working frame feeds every fold fit).
    """
    estimators = list(self.estimators) if getattr(self, "estimators", None) else ([self.estimator] if getattr(self, "estimator", None) is not None else [])
    if not estimators:
        return False
    return all(_estimator_tolerates_nan(e) for e in estimators)


def _impute_frame(X, nan_cols, indicator_cols, verbose):
    """Median/mode-impute the NaN columns of a DataFrame on a shallow copy, appending the requested missingness indicators from the pre-impute masks."""
    # Capture the PRE-impute missingness masks for the requested indicator columns BEFORE fillna,
    # so an ``is_missing__{col}`` indicator reflects the original missingness pattern (MNAR signal).
    indicator_masks: dict = {}
    for c in indicator_cols:
        if c not in X.columns:
            if verbose:
                log_throttle(logger, "rfecv_nan_policy_indicator_col_missing", logging.WARNING, "RFECV nan_indicator_cols: %r not in X; skipping indicator.", c)
            continue
        indicator_masks[c] = X[c].isna().to_numpy().astype(np.int8)

    # Work on a shallow copy so the caller's frame is never mutated; column reassignment below
    # only rebinds the imputed columns (no full-frame value copy of the untouched columns).
    X = X.copy(deep=False)
    for c in nan_cols:
        col = X[c]
        if pd.api.types.is_numeric_dtype(col) and not isinstance(col.dtype, pd.CategoricalDtype):
            arr = col.to_numpy(dtype=float, na_value=np.nan)
            med = float(np.nanmedian(arr)) if np.isfinite(arr).any() else 0.0
            # Intentional float64: nullable Int64 rejects a fractional median and int64[pyarrow] silently truncates it, so the fill happens in float64.
            if not (isinstance(col.dtype, np.dtype) and col.dtype.kind == "f"):
                col = col.astype("float64")  # Intentional float64: a fractional median needs it (see above)
            X[c] = col.fillna(med)
        else:
            # Non-numeric (object / string / category, e.g. a Decimal or Timestamp column):
            # a numeric median is meaningless and ``to_numpy(dtype=float, ...)`` raises. Fall
            # back to mode-imputation so the graceful-impute contract holds for every dtype.
            non_null = col.dropna()
            if non_null.empty:
                continue
            fill_value = non_null.mode().iloc[0]
            if isinstance(col.dtype, pd.CategoricalDtype) and fill_value not in col.cat.categories:
                col = col.cat.add_categories([fill_value])
            X[c] = col.fillna(fill_value)

    for c, mask in indicator_masks.items():
        name = f"{INDICATOR_PREFIX}{c}"
        if name not in X.columns:
            X[name] = mask

    if verbose:
        logger.info(
            "RFECV nan_in_X_policy='impute': median-imputed %d column(s) with NaN " "(core estimator does not tolerate NaN).",
            len(nan_cols),
        )
    return X

def _impute_array(X, indicator_cols, verbose):
    """Median-impute an ndarray's NaN cells on a float copy; indicators need column names, so they are skipped with a warning."""
    arr = np.array(X, dtype=float, copy=True)
    if indicator_cols and verbose:
        logger.warning("RFECV nan_in_X_policy: nan_indicator_cols requires a named DataFrame; " "ignoring indicators for ndarray X.")
    for j in range(arr.shape[1]):
        col = arr[:, j]
        mask = np.isnan(col)
        if mask.any():
            finite = col[~mask]
            med = float(np.median(finite)) if finite.size else 0.0
            arr[mask, j] = med
    if verbose:
        logger.info("RFECV nan_in_X_policy='impute': median-imputed ndarray X NaN cells.")
    return arr


def apply_nan_in_X_policy(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
    """Resolve ``nan_in_X_policy`` against the (sanitised) working frame ``X``; return the possibly-modified X.

    Only acts when X actually contains NaN - a NaN-free frame returns unchanged (byte-identical selection).
    ndarray X is handled too (median-impute in place on the local copy; indicators are pandas-only and skipped
    with a warning for raw ndarray input, since they need column names).
    """
    policy = getattr(self, "nan_in_X_policy", "impute")
    if policy not in ("impute", "raise"):
        raise ValueError(f"nan_in_X_policy must be 'impute' or 'raise'; got {policy!r}.")

    verbose = getattr(self, "verbose", 0)

    if isinstance(X, pd.DataFrame):
        nan_cols = [c for c in X.columns if X[c].isna().any()]
        has_nan = bool(nan_cols)
    else:
        has_nan = _array_has_nan(X)
        nan_cols = []

    if not has_nan:
        return X

    if policy == "raise":
        # Preserve the strict legacy crash so benchmarks / replay can pin it. Raise the same
        # message shape sklearn's validate_data would produce so existing ``except ValueError`` chains match.
        raise ValueError(
            "Input X contains NaN. RFECV(nan_in_X_policy='raise') reproduces the strict legacy "
            "behaviour; pass nan_in_X_policy='impute' (the default) for graceful median-imputation."
        )

    # policy == "impute"
    if _any_core_tolerates_nan(self):
        if verbose:
            logger.info("RFECV: X has NaN but the core estimator natively tolerates it; passing NaN through " "(no imputation).")
        return X

    indicator_cols = tuple(getattr(self, "nan_indicator_cols", ()) or ())

    if isinstance(X, pd.DataFrame):
        return _impute_frame(X, nan_cols, indicator_cols, verbose)
    return _impute_array(X, indicator_cols, verbose)
