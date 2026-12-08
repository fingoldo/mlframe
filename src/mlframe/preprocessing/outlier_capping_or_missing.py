"""``outlier_cap_or_missing``: winsorize outliers vs. treat-as-missing-then-impute, one togglable transform.

Source: bestpractice_feature-engineering-general.md section 4 -- IQR-based capping vs. converting outliers to
NaN then imputing, two established outlier-treatment recipes. mlframe's existing outlier handling
(``preprocessing.outliers.reject_outliers`` drops flagged rows; ``preprocessing.outlier_policy.apply_outlier_policy``
does a single fixed quantile-clip for non-tree models or an added score column for tree models) has neither a
capping-vs-missingness MODE TOGGLE nor a skewness-driven threshold rule -- this module is the genuinely missing
piece: per column, pick the outlier bound rule (mean +/- 3*std for near-symmetric data, IQR*1.5 for skewed data,
selected by a skewness test) then either clip values to that bound (``mode="cap"``) or replace them with NaN and
median-impute (``mode="missing_impute"``, composing with the sibling ``missing_indicator_pairing`` module for a
paired flag when the caller wants one).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import skew

# |skewness| below this is treated as "near-symmetric" -> mean +/- 3*std bound; above it the distribution is
# skewed enough that a symmetric bound would clip one tail far more aggressively than the other, so the more
# robust IQR*1.5 rule is used instead. 1.0 is the common textbook skewness-classification cutoff (|skew| > 1 =
# "highly skewed").
_SKEW_THRESHOLD = 1.0

# Symmetric heavy-tailed contamination (e.g. outliers injected on BOTH sides) can leave skewness near zero
# while still inflating the raw std enough that mean+/-3*std stops being a useful bound -- the std is computed
# FROM the very values it is meant to bound, so a few extreme points on each side can blow it out to where the
# resulting bound no longer catches anything (empirically verified: biz_value synthetic with symmetric +/-
# corruption originally produced a bound wide enough that capping did nothing and RMSE got WORSE than
# untreated). Guard by comparing the raw std against a robust sigma estimate from the IQR (IQR / 1.349 ~=
# std under normality); if the raw std is inflated well beyond that, fall back to the outlier-robust IQR rule
# regardless of skewness.
_STD_INFLATION_RATIO = 1.5

# MAD (Median Absolute Deviation) is the textbook highest-breakdown-point (50%) location-scale estimator,
# vs. IQR's ~25% and mean/std's ~0%, so it was tried as a REPLACEMENT for the IQR fallback above (the branch
# that fires when symmetric contamination inflates std past the guard). Empirical A/B on synthetic symmetric
# two-sided contamination at 1/5/10/20/30/35/40/45/48% (script: see PROJECTS.md entry for this module) showed
# IQR*1.5 bounds are consistently TIGHTER than MAD*1.4826*3 bounds and give equal-or-lower downstream Ridge
# RMSE at every contamination level tested -- MAD never wins here. Reason: for *symmetric* two-sided
# contamination (the guard's actual trigger condition), both Q1/Q3 and the median/MAD degrade together, so
# IQR's textbook 25% breakdown point (derived for one-sided contamination) doesn't apply and its narrower
# 1.5x multiplier keeps winning. So MAD is kept as an explicit opt-in rule (``rule="mad"``) for callers who
# know their data profile favors it, but it does NOT replace IQR as the automatic guard fallback.
_MAD_TO_SIGMA = 1.4826
_MAD_K = 3.0


def _mad_bounds(finite: np.ndarray) -> Tuple[float, float]:
    """Return ``(lower, upper)`` outlier bounds from the median-absolute-deviation rule."""
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    if mad == 0.0:
        return -np.inf, np.inf
    sigma = _MAD_TO_SIGMA * mad
    return median - _MAD_K * sigma, median + _MAD_K * sigma


def _column_bounds(values: np.ndarray, rule: str = "auto") -> Tuple[float, float]:
    """Return ``(lower, upper)`` outlier bounds for one column.

    ``rule="auto"`` (default) picks by skewness + std-inflation check, as before. ``rule="iqr"`` or
    ``rule="mad"`` force that specific rule regardless of skewness/inflation -- MAD is provided as an explicit
    opt-in (see the A/B note above on why it is not the automatic fallback).
    """
    if rule not in ("auto", "iqr", "mad"):
        raise ValueError(f"_column_bounds: rule must be 'auto', 'iqr' or 'mad'; got {rule!r}.")
    finite = values[np.isfinite(values)]
    if finite.size < 4:
        return -np.inf, np.inf
    q1, q3 = np.percentile(finite, [25, 75])
    iqr = q3 - q1

    def _iqr_bounds() -> Tuple[float, float]:
        """Return ``(lower, upper)`` outlier bounds from the 1.5x IQR rule."""
        if iqr == 0.0:
            return -np.inf, np.inf
        return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)

    if rule == "iqr":
        return _iqr_bounds()
    if rule == "mad":
        return _mad_bounds(finite)

    s = float(skew(finite))
    mean, std = float(finite.mean()), float(finite.std())
    if abs(s) > _SKEW_THRESHOLD or std == 0.0:
        return _iqr_bounds()
    robust_sigma = iqr / 1.349 if iqr > 0.0 else std
    if robust_sigma > 0.0 and std > robust_sigma * _STD_INFLATION_RATIO:
        return _iqr_bounds()
    return mean - 3.0 * std, mean + 3.0 * std


def outlier_cap_or_missing(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    mode: str = "cap",
    rule: str = "auto",
) -> pd.DataFrame:
    """Winsorize (``mode="cap"``) or NaN-then-median-impute (``mode="missing_impute"``) outliers per column.

    Per column, the outlier bound rule is auto-selected by a skewness test: near-symmetric columns
    (|skewness| <= 1.0) use ``mean +/- 3*std``; skewed columns use ``IQR * 1.5`` (Tukey's fences), which is
    more robust to a heavy tail than a symmetric bound would be. Bounds are always computed from the values
    passed in ``df``. For a leakage-free train/test split use the fit/apply pair directly:
    ``state = fit_outlier_cap_or_missing(X_train, ...)`` then ``apply_outlier_cap_or_missing(X_test, state)``.
    This single-frame wrapper is exactly ``apply(df, fit(df))`` and is only correct when ``df`` IS the fit set --
    calling it on a test frame recomputes the bounds from the test distribution.

    Parameters
    ----------
    df
        Source frame.
    columns
        Numeric columns to treat; defaults to all numeric columns.
    mode
        ``"cap"`` clips values to the computed bound (winsorization); ``"missing_impute"`` replaces
        out-of-bound values with NaN, then median-imputes (median computed AFTER the outlier-to-NaN swap, so
        it is not itself distorted by the outliers being replaced).
    rule
        Bound rule: ``"auto"`` (default) picks by skewness + std-inflation check (mean+/-3std, IQR*1.5, or
        the IQR fallback -- see ``_column_bounds``). ``"iqr"`` or ``"mad"`` force that rule for every column.
        MAD (median +/- 3*1.4826*MAD, 50% breakdown point) is opt-in, not the default: an A/B on symmetric
        contamination from 1% to 48% found IQR*1.5 matches or beats it at every level tested, so it is not
        auto-selected -- pass ``rule="mad"`` explicitly if your data profile is known to favor it.

    Returns
    -------
    pd.DataFrame
        ``df`` (shallow copy) with each treated column's outliers capped or replaced+imputed in place.
    """
    return apply_outlier_cap_or_missing(df, fit_outlier_cap_or_missing(df, columns=columns, mode=mode, rule=rule))


def fit_outlier_cap_or_missing(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    mode: str = "cap",
    rule: str = "auto",
) -> dict:
    """Learn per-column outlier bounds (and the imputation median) from ``df``, for replay on another frame.

    The module documented "apply the returned bounds' equivalent transform to test data" while returning only a
    DataFrame, so a caller following that discipline had no bounds to reuse: the only options were re-running
    the whole function on the test frame -- recomputing mean/std or IQR from the TEST distribution, which is
    exactly the "outlier threshold chosen on the data it then filters" pattern -- or reimplementing the private
    ``_column_bounds`` at the call site. The three sibling modules in this package (``rare_count_pruning``,
    ``regime_conditioned_imputation``, ``missing_indicator_pairing``) all ship an explicit fit/apply pair.

    ``mode="missing_impute"`` persists the median too: it is computed AFTER the outlier-to-NaN swap on the FIT
    frame, so replaying it on a test frame keeps the same replacement value rather than deriving a new one from
    the rows being transformed.

    Returns
    -------
    dict
        Opaque state for :func:`apply_outlier_cap_or_missing`: ``{"mode", "rule", "columns": {col: {"lower",
        "upper", "median"}}}``.
    """
    if mode not in ("cap", "missing_impute"):
        raise ValueError(f"fit_outlier_cap_or_missing: mode must be 'cap' or 'missing_impute'; got {mode!r}.")
    cols = list(columns) if columns is not None else [c for c in df.select_dtypes(include=[np.number]).columns]

    state: dict = {"mode": mode, "rule": rule, "columns": {}}
    for col in cols:
        values = df[col].to_numpy(dtype=np.float64)
        lower, upper = _column_bounds(values, rule=rule)
        if not np.isfinite(lower) and not np.isfinite(upper):
            continue
        median = float("nan")
        if mode == "missing_impute":
            treated = values.copy()
            treated[(values < lower) | (values > upper)] = np.nan
            median = float(np.nanmedian(treated)) if np.isfinite(treated).any() else float("nan")
        state["columns"][col] = {"lower": float(lower), "upper": float(upper), "median": median}
    return state


def apply_outlier_cap_or_missing(df: pd.DataFrame, state: dict) -> pd.DataFrame:
    """Replay the bounds learned by :func:`fit_outlier_cap_or_missing` on ``df``.

    Columns present in ``state`` but absent from ``df`` are skipped, matching the schema-forgiving convention
    the sibling apply functions in this package use.
    """
    mode = state.get("mode", "cap")
    out = df.copy(deep=False)
    for col, col_state in state.get("columns", {}).items():
        if col not in out.columns:
            continue
        values = out[col].to_numpy(dtype=np.float64)
        lower, upper = col_state["lower"], col_state["upper"]
        is_outlier = (values < lower) | (values > upper)
        if not is_outlier.any():
            continue
        if mode == "cap":
            # Restore the ORIGINAL dtype in cap mode. Capping introduces no NaN and, for integer bounds, no
            # fractional part either -- but the write-back came from a float64 working array, so an int32 count
            # feature silently became float64. That is not cosmetic here: `cleaning.is_variable_truly_continuous`
            # branches on the `np.modf` fractional structure, and a float64 column of integers gives different
            # n_unique_ints / n_unique_fracts accounting than an int column, which can flip the
            # discrete-vs-continuous classification and with it the rare-value cleaning path.
            _capped = np.clip(values, lower, upper)
            _orig_dtype = out[col].dtype
            if np.issubdtype(_orig_dtype, np.integer) and np.all(_capped == np.floor(_capped)):
                out[col] = _capped.astype(_orig_dtype)
            elif _orig_dtype.kind == "f":
                out[col] = _capped.astype(_orig_dtype)  # keep float32/float16 columns in their own precision
            else:
                out[col] = _capped
        else:
            treated = values.copy()
            treated[is_outlier] = col_state["median"]
            _orig_dtype = out[col].dtype
            out[col] = treated.astype(_orig_dtype) if _orig_dtype.kind == "f" else treated  # replace mode introduces the median, which may be fractional -> float is correct
    return out


__all__ = ["outlier_cap_or_missing", "fit_outlier_cap_or_missing", "apply_outlier_cap_or_missing"]
