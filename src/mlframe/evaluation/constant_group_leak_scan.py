"""Scan for a target that's suspiciously near-constant within groups of a low-cardinality/date column.

A real, repeatedly-reported data-generation quirk: grouping the target by some innocuous-looking column
(application date, batch id, a categorical field) reveals the target is nearly CONSTANT within each group --
not because that column is genuinely predictive, but because of how the data was generated/labeled (a
Smart-Recruits-2016 team found "the target variable when grouped by application date gave a constant
percentage", a de facto leak that dominated everything else once found). This is a lightweight EDA-style
companion to adversarial validation: for each candidate grouping column, compare each group's target
mean/variance against the overall distribution and flag groups that are suspiciously more deterministic than
chance.
"""
from __future__ import annotations

from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd


def _column_stats(df: pd.DataFrame, group_cols: Sequence[str], y: np.ndarray, min_group_size: int) -> tuple[pd.DataFrame, int]:
    """Shared groupby-var/size computation for a single column or a tuple of columns (compound key)."""
    if len(group_cols) == 1:
        group_key = df[group_cols[0]].to_numpy()
    else:
        # a tuple-of-values key so distinct compound combinations don't collide (pandas groupby handles a
        # list of Series natively, but building the key once keeps the single- and multi-column paths identical).
        group_key = pd.MultiIndex.from_frame(df[list(group_cols)])
    stats = pd.DataFrame({"group": group_key, "y": y}).groupby("group", observed=True)["y"].agg(["var", "size", "sum"])
    eligible = stats[stats["size"] >= min_group_size].dropna(subset=["var"])
    return eligible, int(stats.shape[0])


def _scan_one(name: object, group_cols: Sequence[str], df: pd.DataFrame, y: np.ndarray, min_group_size: int, overall_var: float, variance_ratio_threshold: float, family_alpha: float = 0.05) -> dict:
    """Score one candidate column (or column combo) for the constant-target-per-group leak pattern."""
    eligible, n_groups = _column_stats(df, group_cols, y, min_group_size)
    if eligible.empty:
        return {
            "column": name,
            "n_groups": n_groups,
            "n_eligible_groups": 0,
            "min_group_variance_ratio": np.nan,
            "min_group_variance_pvalue": np.nan,
            "worst_group_value": None,
            "worst_group_size": 0,
            "flagged": False,
        }
    # positional argmin + iloc (not idxmin + .loc[tuple, col]) -- a tuple worst-group label from a MultiIndex
    # (compound-key combo mode) is otherwise mis-parsed by .loc as a (row, col) locator pair.
    worst_pos = int(np.argmin(eligible["var"].to_numpy()))
    worst = eligible.index[worst_pos]
    min_ratio = float(eligible["var"].iloc[worst_pos] / overall_var)

    # The minimum over MANY groups is not a fair test: a date column with 800 eligible groups contains, by chance
    # alone, some group whose variance sits below 0.1x the overall variance, and the scan reported it as a de facto
    # leak. Under the null (the column partitions rows at random) a group of size m has (m-1)*s^2/sigma^2 ~ chi2_{m-1},
    # so each group's ratio carries a p-value; the smallest of them is corrected for how many groups were searched
    # (Sidak over the eligible groups, which is why ``n_groups`` existed in the output but never in the decision).
    from scipy.stats import binom, chi2

    _sizes = eligible["size"].to_numpy().astype(np.int64)
    _ratios = (eligible["var"].to_numpy() / overall_var) if overall_var > 0 else np.full(_sizes.shape, np.nan)
    _dof = np.maximum(_sizes - 1, 1)
    if bool(np.isin(y, (0.0, 1.0)).all()):
        # Binary target: the chi-square-on-variance null assumes a normal target and gives p=0 for any all-zero group, so every rare-class
        # column flagged. Exact binomial instead: P(minority count <= k or >= m-k) under the overall rate.
        _rate = float(np.mean(y))
        _ones = np.rint(eligible["sum"].to_numpy()).astype(np.int64)
        _k = np.minimum(_ones, _sizes - _ones)
        _p_per_group = np.minimum(1.0, binom.cdf(_k, _sizes, _rate) + binom.sf(_sizes - _k - 1, _sizes, _rate))
    else:
        with np.errstate(invalid="ignore"):
            _p_per_group = chi2.cdf(_ratios * _dof, _dof)
    _p_min = float(np.nanmin(_p_per_group)) if np.isfinite(_p_per_group).any() else np.nan
    _n_eligible = int(eligible.shape[0])
    _p_adj = float(1.0 - (1.0 - _p_min) ** _n_eligible) if np.isfinite(_p_min) else np.nan
    return {
        "column": name,
        "n_groups": n_groups,
        "n_eligible_groups": _n_eligible,
        "min_group_variance_ratio": min_ratio,
        "min_group_variance_pvalue": _p_adj,
        "worst_group_value": worst,
        "worst_group_size": int(eligible["size"].iloc[worst_pos]),
        "flagged": bool(min_ratio < variance_ratio_threshold and (not np.isfinite(_p_adj) or _p_adj < family_alpha)),
    }


def constant_group_target_scan(
    df: pd.DataFrame,
    y: np.ndarray,
    candidate_cols: Sequence[str],
    min_group_size: int = 20,
    variance_ratio_threshold: float = 0.1,
    family_alpha: float = 0.05,
    combo_max_size: int = 1,
    combo_max_cols: int = 8,
) -> pd.DataFrame:
    """Flag candidate grouping columns whose groups have suspiciously low target variance vs the overall pool.

    Parameters
    ----------
    df
        Frame containing the candidate grouping columns.
    y
        ``(n_samples,)`` target array (binary or continuous), aligned to ``df``.
    candidate_cols
        Low-cardinality/date-like columns to test as potential leak keys.
    min_group_size
        Groups smaller than this are excluded from a column's "worst group" summary (too few rows for a
        variance estimate to mean anything, would otherwise dominate the flag by chance).
    variance_ratio_threshold
        A column is flagged when its LOWEST within-group variance (among groups meeting ``min_group_size``),
        divided by the overall target variance, falls below this ratio -- i.e. at least one group is far more
        deterministic than the target is overall.
    family_alpha
        The ratio alone is a minimum over however many groups the column has, and a column with hundreds of eligible
        groups clears any fixed ratio by chance. Each group's variance ratio is turned into a chi-square p-value, the
        smallest is Sidak-corrected for the number of eligible groups, and a column is flagged only when that
        corrected p-value is below ``family_alpha`` as well. The value is reported as ``min_group_variance_pvalue``.
    combo_max_size
        Opt-in multi-column mode. ``1`` (default) reproduces the original single-column-only scan exactly.
        ``2`` additionally scans every 2-way combination of ``candidate_cols`` (up to ``combo_max_cols`` of
        them) as a COMPOUND grouping key -- some leaks only produce a constant target percentage under a
        joint key (e.g. branch x weekday) even though no individual column shows the pattern alone. ``3``
        additionally scans 3-way combinations. Combination cost is O(k^combo_max_size) in the number of
        columns considered, hence the ``combo_max_cols`` cap.
    combo_max_cols
        Caps how many of the leading ``candidate_cols`` are considered for combination generation (single-
        column rows are still emitted for every column in ``candidate_cols`` regardless of this cap). Bounds
        the combinatorial blow-up: e.g. ``combo_max_cols=8, combo_max_size=2`` is at most C(8,2)=28 extra
        groupbys, not C(len(candidate_cols), 2).

    Returns
    -------
    pd.DataFrame
        One row per candidate column (and, when ``combo_max_size > 1``, per scanned column combination):
        ``{"column", "n_groups", "min_group_variance_ratio", "worst_group_value", "worst_group_size",
        "flagged"}``, sorted by ``min_group_variance_ratio`` ascending (most leak-suspicious first).
        ``column`` holds a single column name for single-column rows and a tuple of column names for combo
        rows. ``NaN``/skipped when a column (or combo) has no group meeting ``min_group_size``.
    """
    if combo_max_size < 1:
        raise ValueError(f"constant_group_target_scan: combo_max_size must be >= 1, got {combo_max_size}")

    y = np.asarray(y, dtype=np.float64)
    # np.var is NOT NaN-safe, unlike the per-group pandas groupby(...).var() used below (skipna by
    # default) -- a single NaN in y would otherwise make overall_var itself NaN, and `NaN <= 0.0` is
    # False, so the zero-variance guard below would never fire; every row's min_group_variance_ratio
    # would then silently come out NaN (x / NaN) with flagged=False, hiding a real leak with no error.
    if np.isnan(y).any():
        raise ValueError("constant_group_target_scan: y contains NaN; drop or impute NaN target rows before scanning.")
    overall_var = float(np.var(y, ddof=1)) if len(y) > 1 else 0.0
    if overall_var <= 0.0:
        raise ValueError("constant_group_target_scan: y has zero overall variance -- nothing to compare groups against")

    rows = [_scan_one(col, (col,), df, y, min_group_size, overall_var, variance_ratio_threshold, family_alpha) for col in candidate_cols]

    if combo_max_size > 1:
        combo_cols = list(candidate_cols)[:combo_max_cols]
        for depth in range(2, combo_max_size + 1):
            rows.extend(
                _scan_one(combo, combo, df, y, min_group_size, overall_var, variance_ratio_threshold, family_alpha) for combo in combinations(combo_cols, depth)
            )

    # pd.DataFrame([]) has no columns for sort_values to find -- an empty candidate_cols (and no combo
    # rows either) would otherwise raise KeyError instead of returning an empty, correctly-columned frame.
    columns = ["column", "n_groups", "min_group_variance_ratio", "worst_group_value", "worst_group_size", "flagged"]
    if not rows:
        return pd.DataFrame(columns=columns)
    result = pd.DataFrame(rows)
    return result.sort_values("min_group_variance_ratio", ascending=True, na_position="last").reset_index(drop=True)


__all__ = ["constant_group_target_scan"]
