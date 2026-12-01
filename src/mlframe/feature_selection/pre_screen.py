"""Unsupervised pre-screen filter for the training suite.

Drops columns that are trivially useless BEFORE the expensive per-target FS pipeline
(MRMR / RFECV / BorutaShap) runs. Conservative defaults only:

  - variance below ``max(variance_threshold, 1e-24)`` (default 0.0): constant / no-information columns.
    The 1e-24 floor catches double precision FP noise on literal-constant columns (where ``np.full(n, c).var()`` lands
    at ~1e-28); without it ``var() == 0`` literally never matches for non-integer constants.
  - null fraction > ``null_fraction_threshold`` (default 0.99): columns that are almost entirely missing.

Train-only fit by contract: caller computes the drop set on the train split, then reapplies
to val / test. The pre-screen never reads val / test, so it cannot leak distribution
information from held-out data. Aggressive correlation / cardinality filters are intentionally
out of scope - those risk dropping joint-informative features and would break MRMR's strength.

Returns the list of columns to drop. ``compute_unsupervised_drops`` is polars / pandas agnostic;
``apply_drops`` reapplies the list across both backends.

Located in ``mlframe.feature_selection`` (NOT under ``.filters``) so importing it does not
trigger the heavy ``filters/__init__.py`` star-import that cascades into ``_numba_utils``
and pays ~0.8s of @njit decorator init at module load (numba caching.py stat-checks). On
combos that never use MRMR this saved cold-start time per process.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable

import numpy as np

logger = logging.getLogger(__name__)

try:
    import polars as pl
except ImportError:
    pl = None  # type: ignore[assignment]

try:
    import pandas as pd
except ImportError:
    pd = None

from mlframe.utils.log_throttle import log_throttle
from ._selection_log import logs_selection


def _summ_pre_screen(res, b):
    """Selection-summary fragment of ``pre_screen`` for the end-of-fit log."""
    df = b.arguments["train_df"]
    return res, int(df.shape[1]) if hasattr(df, "shape") and len(df.shape) == 2 else len(res), "constant / near-all-null columns"


def _polars_missing_count(col: Any, col_name: str) -> int:
    """Missing values of a polars column: nulls plus float NaN (polars keeps them apart, pandas counts both, so the two backends must agree)."""
    try:
        count = int(col.null_count())
        if col.dtype.is_float():
            count += int(col.is_nan().sum())
        return count
    except Exception as e:
        log_throttle(logger, "pre_screen.hot_loop_warning", logging.WARNING, "null_count() failed for column %r, treating as 0: %s", col_name, e)
        return 0


@logs_selection("pre_screen", _summ_pre_screen, what="dropped")
def compute_unsupervised_drops(
    train_df: Any,
    variance_threshold: float = 0.0,
    null_fraction_threshold: float = 0.99,
    protected_columns: Iterable[str] = (),
) -> list[str]:
    """Compute the list of columns to drop given a train-only frame.

    Parameters
    ----------
    train_df : polars.DataFrame | pandas.DataFrame
        The training split (val / test must NOT be passed - train-only fit by contract).
    variance_threshold : float
        Drop columns where ``var() <= variance_threshold``. Default 0.0 (drops only effectively
        constant columns; the <= is robust to ~1e-28 FP noise on literal-constant float columns).
    null_fraction_threshold : float
        Drop columns where ``null_count / len > null_fraction_threshold``. Default 0.99.
    protected_columns : iterable of str
        Column names that must never be dropped (e.g. target columns, group_id columns).

    Returns
    -------
    list[str]
        Sorted list of column names to drop. Empty list if nothing matches.
    """
    if train_df is None:
        return []
    protected = set(protected_columns) if protected_columns else set()
    n_rows = int(train_df.shape[0]) if hasattr(train_df, "shape") else 0
    if n_rows == 0:
        return []

    drops: set[str] = set()
    # Float-noise floor: pd.Series(np.full(n, 3.14)).var() returns ~1.24e-28, not 0.0, so a literal
    # ``<= 0.0`` check would never fire on constant float columns. Use the larger of caller's threshold
    # and 1e-24 to make "variance = 0" the intuitive contract regardless of underlying FP arithmetic.
    _var_cutoff = max(float(variance_threshold), 1e-24)

    # Polars branch
    if pl is not None and isinstance(train_df, pl.DataFrame):
        null_cutoff = null_fraction_threshold * n_rows
        for col_name in train_df.columns:
            if col_name in protected:
                continue
            col = train_df[col_name]
            null_count = _polars_missing_count(col, col_name)
            if null_count > null_cutoff:
                drops.add(col_name)
                continue
            # Variance is well-defined only for numeric dtypes. For non-numeric (string / categorical /
            # struct), the variance==0 rule does not apply; constant string columns are typically caught
            # downstream by the null-fraction or by per-target FS itself. Polars raises for var() on
            # non-numeric so guard via dtype check.
            try:
                dt = col.dtype
                is_numeric = dt.is_numeric() if hasattr(dt, "is_numeric") else False
            except Exception as e:
                log_throttle(logger, "pre_screen.hot_loop_warning", logging.WARNING, "dtype numeric check failed for column %r, treating as non-numeric: %s", col_name, e)
                is_numeric = False
            if not is_numeric:
                continue
            var_failed = False
            try:
                # Polars propagates a float NaN through var() (nulls are skipped, NaNs are not); pandas skips both, so drop the NaNs to agree with the pandas branch.
                var_val = col.drop_nans().var() if col.dtype.is_float() else col.var()
            except Exception as e:
                log_throttle(logger, "pre_screen.hot_loop_warning", logging.WARNING, "var() failed for column %r: %s", col_name, e)
                var_val = None
                var_failed = True
            if var_failed:
                continue  # var() could not be computed: keep the column rather than dropping it as constant
            if var_val is None:
                # All-null after the null check would have been caught above; treat as constant.
                drops.add(col_name)
                continue
            try:
                # Use <= rather than == because floating-point arithmetic on constant columns can
                # yield var ~= 1e-28 instead of exact zero (numerical floor of float64 fma).
                if not float(var_val) > _var_cutoff:  # type: ignore[arg-type]  # polars Series.var() is typed float|timedelta|None; the is_numeric() guard above rules out timedelta at runtime
                    drops.add(col_name)
            except (TypeError, ValueError):
                pass
        return sorted(drops)

    # Pandas branch
    if pd is not None and isinstance(train_df, pd.DataFrame):
        null_cutoff = null_fraction_threshold * n_rows
        col_labels = list(train_df.columns)
        _scan_columns_for_unsupervised_drops(col_labels, protected, train_df, n_rows, null_cutoff, drops, _var_cutoff)
        return sorted(drops)

    return []


def _column_null_count(col, col_name, n_rows):
    """Return the null count for one column, treating a failed ``isna().sum()`` as zero nulls."""
    try:
        if isinstance(col.dtype, pd.SparseDtype):
            sp_arr = col.values  # pd.arrays.SparseArray
            fill_v = sp_arr.fill_value
            fill_is_nan = isinstance(fill_v, float) and np.isnan(fill_v)
            # null_count = NaN in fill + NaN in stored sp_values
            sp_vals = np.asarray(sp_arr.sp_values)
            n_stored = sp_vals.size
            n_unfilled = n_rows - n_stored
            stored_nan_count = int(np.isnan(sp_vals).sum()) if sp_vals.dtype.kind == "f" else 0
            return (n_unfilled if fill_is_nan else 0) + stored_nan_count
        # Fast null-count path (bit-identical to ``col.isna().sum()``): for a plain numpy
        # float column, ``isna`` is exactly ``np.isnan`` on the underlying buffer, but
        # ``col.isna()`` allocates a fresh boolean Series + dispatches through pandas'
        # nanops before summing (~6x slower per cProfile: 61us -> 11us/col).
        # For numpy integer / bool columns no value can be null, so the count is exactly 0
        # without touching the data at all. Every other dtype (object/None, datetime/NaT,
        # nullable Int/Float ext, category, etc.) falls back to the exact ``isna().sum()``.
        _np_dt = col.dtype
        # ``np.issubdtype`` raises TypeError on a pandas extension dtype (Float64 / Int64 / category / string), so only a plain numpy dtype takes the fast paths.
        if isinstance(_np_dt, np.dtype):
            if _np_dt.kind == "f":
                return int(np.isnan(col.to_numpy()).sum())
            if _np_dt.kind in "iub":
                return 0
        return int(col.isna().sum())
    except Exception as e:
        log_throttle(logger, "pre_screen_isna_sum_failed", logging.WARNING, "isna().sum() failed for column %r, treating its null count as 0: %s", col_name, e)
        return 0


def _scan_columns_for_unsupervised_drops(col_labels, protected, train_df, n_rows, null_cutoff, drops, _var_cutoff):
    """Append to drops every non-protected column that is mostly null, constant, or below the variance cutoff."""
    for col_pos, col_name in enumerate(col_labels):
        if col_name in protected:
            continue
        # Positional access (``.iloc[:, col_pos]``) always yields a Series; ``train_df[col_name]`` returns a DataFrame on duplicate column names, whose ``.dtype`` access raises.
        col = train_df.iloc[:, col_pos]
        # SparseDtype-aware null check: ``Series.isna()`` on a
        # pd.SparseDtype column with ``fill_value=NaN`` returns True
        # for every UNFILLED cell, conflating sparse storage (which
        # is by design "mostly fill_value") with "mostly null". For
        # TF-IDF passthrough (tfidf_keep_sparse=True default), 50
        # vocab features on a 1k-row frame land ~99% unfilled and
        # the pre-screen dropped EVERY tfidf column. Detect sparse
        # and count nulls only among the explicitly-stored values
        # (``sp_values``), which represents the real non-fill data
        # the model will actually see.
        _is_sparse = isinstance(col.dtype, pd.SparseDtype)
        null_count = _column_null_count(col, col_name, n_rows)
        if null_count > null_cutoff:
            drops.add(col_name)
            continue
        # ``np.issubdtype(col.dtype, np.number)`` raises TypeError on pandas
        # extension dtypes (CategoricalDtype, StringDtype, DatetimeTZDtype) because
        # those are NOT numpy dtypes. Pre-fix the raise bubbled out of this function
        # entirely on any frame containing a Categorical / String column, taking the
        # whole pre-screen pass down with it. Use pd.api.types.is_numeric_dtype which
        # handles every pandas extension dtype gracefully (returns False for cats /
        # strings, True for the nullable Int / Float ExtensionDtypes).
        if not pd.api.types.is_numeric_dtype(col.dtype):
            continue
        try:
            # Sparse columns: variance computed over just the stored (non-fill) values ignores the
            # fill-value mass entirely - a sparse column with 999 fill cells and one stored value 5.0
            # has a true population variance of ~0.025 (genuinely informative), but variance-of-stored
            # alone reports 0.0 (a single stored value has zero variance by definition) and drops it.
            # Worse, ANY number of identically-valued stored entries (e.g. a rare binary flag stored as
            # three 1.0s among a thousand 0.0s) hits the same false-zero. Reconstruct the closed-form
            # population variance over the FULL column (stored cells + implicit fill-value cells)
            # instead, ignoring NaN cells the same way plain nanvar does.
            if _is_sparse:
                # Intentional float64: closed-form variance from sums of squares; cancellation at policy f32 would corrupt the constant-column floor.
                sp_vals = np.asarray(col.values.sp_values, dtype=np.float64)
                finite_sp = sp_vals[~np.isnan(sp_vals)]
                fill_value = float(col.values.fill_value)
                n_total = int(col.shape[0])
                n_fill_cells = n_total - sp_vals.size  # implicit (non-stored) cells, always == fill_value
                n_fill_valid = 0 if np.isnan(fill_value) else n_fill_cells
                n_valid = int(finite_sp.size) + n_fill_valid
                if n_valid <= 1:
                    var_val = 0.0
                else:
                    # The fill term is added only when there ARE valid fill cells. n_fill_valid is
                    # already 0 for a NaN fill, but 0 * nan is nan, not 0, so keeping the term in the
                    # expression poisons the whole variance and the column is then dropped by the
                    # is-nan branch below - defeating this entire sparse-aware path, which exists to
                    # stop NaN-filled TF-IDF columns being screened out.
                    sum_valid = float(finite_sp.sum())
                    if n_fill_valid:
                        sum_valid += n_fill_valid * fill_value
                    mean_valid = sum_valid / n_valid
                    # Centred, not `sumsq/n - mean**2`. The raw-sum form has a cancellation floor of
                    # ~2.2e-16 * mean**2, so for a sparse price column with fill_value 1e6 that floor is
                    # 2.2e-4 while a genuine within-column variance of 1e-6 sits three orders BELOW it: the
                    # result is noise with a random sign, and there is no `max(var, 0)` clamp, so a negative
                    # one reads as "less variance than the cutoff" and the column is permanently dropped --
                    # reintroducing, in a different regime, exactly the false drop this branch exists to
                    # prevent. Centring keeps the single pass and the closed-form fill term.
                    dev = finite_sp - mean_valid
                    sumsq_centred = float(np.dot(dev, dev))
                    if n_fill_valid:
                        sumsq_centred += n_fill_valid * (fill_value - mean_valid) ** 2
                    var_val = sumsq_centred / n_valid
            else:
                var_val = float(col.var())
        except (TypeError, ValueError):
            var_val = None
        if var_val is None or np.isnan(var_val):
            drops.add(col_name)
            continue
        if var_val <= _var_cutoff:
            drops.add(col_name)


def apply_drops(df: Any, drop_cols: list[str]) -> Any:
    """Return df with ``drop_cols`` removed. Polars / pandas agnostic, idempotent on missing columns."""
    if df is None or not drop_cols:
        return df
    existing = [c for c in drop_cols if c in getattr(df, "columns", [])]
    if not existing:
        return df
    if pl is not None and isinstance(df, pl.DataFrame):
        return df.drop(existing)
    if pd is not None and isinstance(df, pd.DataFrame):
        return df.drop(columns=existing)
    return df
