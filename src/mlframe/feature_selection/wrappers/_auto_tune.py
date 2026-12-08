"""Auto-parameter tuning skeleton for RFECV (TODO A).

The full plan (see TODO.md section A) is to run a synthetic benchmark sweep
across data distributions (normal / heavy-tailed / categorical / mixed),
target types (binary / multiclass / regression), MI strengths, redundancy
patterns - and fit a small classifier that maps a ``DataFingerprint`` -> the
winning ``SearchConfig + FIConfig + RobustnessConfig`` combo from a calibrated
table.

This module ships a STARTING POINT:

1. ``DataFingerprint.from_xy(X, y)`` extracts ~12 cheap signals (n_rows, p,
   target type, target imbalance, p:n ratio, mean col-MI to y, fraction of
   numeric / categorical / high-card columns, fraction of zero-variance,
   max abs Pearson corr to y, presence of nan).

2. ``suggest_configs(fp)`` returns 3 Config objects based on a small
   rule-based table (no ML classifier yet - that's later work). The
   rules encode the bench learnings:
      - p >> n -> prescreen='univariate_ht', init_design_size higher
      - flat/plateau curves (low max-MI) -> n_features_selection_rule='one_se_max'
      - balanced classification with strong signal -> argmax + parsimony bias
      - regression high-noise -> convergence_tol kick in
      - tiny p (<10) -> init_design_size='auto' fallback to 2

3. ``RFECV(auto_tune=True)`` wires the three suggested configs at fit entry
   when the user didn't pass their own.

When the ML-driven table replaces the rule table, the public API stays
identical - only the inner ``suggest_configs`` body changes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from mlframe.feature_selection.wrappers.rfecv.shared import SearchConfig, FIConfig, RobustnessConfig

logger = logging.getLogger(__name__)


def _target_type_and_imbalance(y_arr: np.ndarray, n: int) -> tuple[str, float]:
    """Target type (binary / multiclass / regression) and the imbalance measure of ``y_arr`` over ``n`` rows."""
    # Target type
    # Absolute label cap (mirrors _univariate_ht._MULTICLASS_MAX_LABELS): a sqrt(n)-growing threshold mis-labels a
    # high-cardinality integer regression target (counts / ages / integer-coded ordinals) as 'multiclass' on large n.
    _MAX_LABELS = 50
    # The 0.05 * n rule needs a floor: on a tiny frame (n < 60) it would type a 3-class target as regression.
    max_multiclass = min(_MAX_LABELS, max(5.0, 0.05 * n))
    if y_arr.dtype.kind in "iub":
        uniq = np.unique(y_arr)
    elif y_arr.dtype.kind == "f":
        uniq = np.unique(y_arr[~np.isnan(y_arr)])
    else:
        uniq = np.unique(y_arr)
    if uniq.size == 2:
        target_type = "binary"
    elif uniq.size <= max_multiclass or y_arr.dtype.kind not in "iubf":
        # A non-numeric (string / object) target is never a regression target: std/mean of its labels is undefined.
        target_type = "multiclass"
    else:
        target_type = "regression"
    # Target imbalance
    if target_type in ("binary", "multiclass"):
        # np.unique handles negative / non-contiguous integer labels; np.bincount(astype(int)) would raise
        # on negative labels and silently allocate up-to-max_label bins on sparse high integer codes.
        # Missing labels are not a class: counting NaN as one would deflate the minority share for a float target with gaps.
        labels = y_arr[~np.isnan(y_arr)] if y_arr.dtype.kind == "f" else y_arr
        counts = np.unique(labels, return_counts=True)[1]
        counts = counts[counts > 0]
        target_imbalance = float(counts.min() / counts.sum()) if counts.size else 0.0
    else:
        ystd = float(np.nanstd(y_arr))
        ymean = float(np.nanmean(y_arr))
        target_imbalance = float(ystd / max(abs(ymean), 1e-12))
    return target_type, target_imbalance

def _target_as_float(y_arr: np.ndarray) -> np.ndarray:
    """``y_arr`` as double precision for the correlation signals; non-numeric labels (strings, objects) are factorised, missing -> NaN."""
    try:
        return y_arr.astype(float)
    except (TypeError, ValueError):
        codes = np.asarray(pd.factorize(y_arr.ravel())[0])
        out: np.ndarray = codes.astype(float)
        out[codes < 0] = np.nan
        return out.reshape(y_arr.shape)


def _float_columns(arr: np.ndarray) -> np.ndarray:
    """A double-precision copy of a non-numeric 2-D array: each column is cast when it can be, otherwise factorised (missing values stay NaN).

    ``astype(float)`` on the whole array raised on any string column, which is what a polars frame with a text column reaches this path as, so
    auto-tune was skipped with only a warning (14-F3). Codes of a categorical column are a crude but defined signal for the correlation pass.
    """
    out = np.empty(arr.shape, dtype=np.float64)  # Intentional float64: each column is cast with astype(float), which is double; the block holds strings, so it is a small fingerprint copy
    for j in range(arr.shape[1]):
        col = arr[:, j]
        try:
            out[:, j] = col.astype(float)
        except (TypeError, ValueError):
            codes = np.asarray(pd.factorize(col)[0])
            out[:, j] = np.where(codes < 0, np.nan, codes)
    return out


def _abs_target_corr(col: np.ndarray, yfloat: np.ndarray) -> "float | None":
    """``|corr(col, y)|`` over the rows where both are finite, or None when fewer than 10 rows remain, the column is constant there, or the correlation is not finite."""
    mask = np.isfinite(col) & np.isfinite(yfloat)
    if mask.sum() < 10:
        return None
    if np.nanstd(col[mask]) < 1e-12:
        return None
    rho = float(np.corrcoef(col[mask], yfloat[mask])[0, 1])
    return abs(rho) if np.isfinite(rho) else None


def _array_column_signals(X, y_arr: np.ndarray, p: int) -> tuple[bool, float, float]:
    """NaN presence and the max / mean absolute target correlation of a fully numeric ndarray ``X``."""
    max_corr = 0.0
    mean_corr = 0.0
    # ndarray path - assume fully numeric.
    # Keep a numeric dtype as it is (a float64 twin of a large frame for a heuristic fingerprint is pure waste) and widen one column at a time.
    X_arr = np.asarray(X)
    if X_arr.dtype.kind not in "fiub":
        X_arr = _float_columns(X_arr)
    has_nan = bool(np.isnan(X_arr).any())
    yfloat = _target_as_float(y_arr)
    corrs = []
    for j in range(p):
        rho = _abs_target_corr(X_arr[:, j].astype(float, copy=False), yfloat)
        if rho is not None:
            corrs.append(rho)
    if corrs:
        max_corr = float(np.max(corrs))
        mean_corr = float(np.mean(corrs))
    return has_nan, max_corr, mean_corr


def _array_fraction_signals(X, n: int, p: int) -> tuple[float, float, float]:
    """(frac_numeric, frac_high_card, frac_constant) of an ndarray ``X``, mirroring the DataFrame pass (high-card is integer-typed columns only)."""
    X_arr = np.asarray(X)
    if X_arr.ndim != 2 or p == 0:
        return 1.0, 0.0, 0.0
    if X_arr.dtype.kind not in "fiub":
        return 0.0 if X_arr.dtype.kind in "OUS" else 1.0, 0.0, 0.0
    int_typed = X_arr.dtype.kind in "iub"
    hi_card = const = 0
    for j in range(p):
        col = X_arr[:, j]
        if not int_typed:
            col = col[~np.isnan(col)]
        nu = int(np.unique(col).size)
        if nu <= 1:
            const += 1
        elif int_typed and nu > 0.5 * n:
            hi_card += 1
    return 1.0, hi_card / max(1, p), const / max(1, p)


def _column_signals(X, y_arr: np.ndarray, p: int, n: int) -> tuple[float, float, float, float, float, bool]:
    """Cheap per-column signals of ``X`` against ``y_arr``: fractions, target-correlation stats and NaN presence."""
    # Column-level signals (cheap pass).
    frac_numeric = 1.0
    frac_high_card = 0.0
    frac_constant = 0.0
    max_corr = 0.0
    mean_corr = 0.0
    has_nan = False
    if isinstance(X, pd.DataFrame):
        from pandas.api.types import is_numeric_dtype
        numeric_cols = [c for c in X.columns if is_numeric_dtype(X[c])]
        frac_numeric = len(numeric_cols) / max(1, p)
        hi_card = 0
        const = 0
        corrs = []
        yfloat = _target_as_float(y_arr)
        has_nan = any(bool(X[c].isna().any()) for c in X.columns)
        for c in numeric_cols:
            # to_numpy(dtype=float, na_value=nan) keeps nullable Int64 / Float64 / boolean columns from becoming object arrays holding pd.NA.
            col = X[c].to_numpy(dtype=float, na_value=np.nan)
            try:
                nu = int(X[c].nunique(dropna=True))
            except (TypeError, ValueError):
                nu = -1
            if nu <= 1:
                const += 1
                continue
            # 'high-card' is meaningful only for INTEGER-typed columns where
            # nunique > 0.5*n suggests a hash / ID-like encoding. Continuous
            # floats trivially exceed this threshold and are NOT high-card.
            if X[c].dtype.kind in "iub" and nu > 0.5 * n:
                hi_card += 1
            rho = _abs_target_corr(col, yfloat)
            if rho is not None:
                corrs.append(rho)
        frac_high_card = hi_card / max(1, p)
        frac_constant = const / max(1, p)
        if corrs:
            max_corr = float(np.max(corrs))
            mean_corr = float(np.mean(corrs))
    else:
        has_nan, max_corr, mean_corr = _array_column_signals(X, y_arr, p)
        frac_numeric, frac_high_card, frac_constant = _array_fraction_signals(X, n, p)
    return frac_numeric, frac_high_card, frac_constant, max_corr, mean_corr, has_nan

@dataclass(frozen=True)
class DataFingerprint:
    """Cheap (X, y) signals consumed by the auto-tuner. All computed in O(n*p)."""

    n_rows: int
    n_features: int
    target_type: str  # 'binary' | 'multiclass' | 'regression'
    target_imbalance: float  # min-class fraction for classification; std/mean for regression
    p_n_ratio: float
    frac_numeric: float
    frac_high_card: float
    frac_constant: float
    max_abs_corr_to_y: float
    mean_abs_corr_to_y: float
    has_nan: bool

    @classmethod
    def from_xy(cls, X, y) -> "DataFingerprint":
        """Compute a ``DataFingerprint`` (shape, target type, numeric/high-card/constant column fractions, target correlation stats, NaN presence) from raw ``(X, y)``, used by ``suggest_configs`` to pick sensible defaults."""
        if hasattr(X, "shape"):
            n, p = int(X.shape[0]), int(X.shape[1])
        else:
            arr = np.asarray(X)
            n, p = int(arr.shape[0]), int(arr.shape[1])
        y_arr = np.asarray(y)
        target_type, target_imbalance = _target_type_and_imbalance(y_arr, n)
        frac_numeric, frac_high_card, frac_constant, max_corr, mean_corr, has_nan = _column_signals(X, y_arr, p, n)
        return cls(
            n_rows=n, n_features=p, target_type=target_type,
            target_imbalance=target_imbalance,
            p_n_ratio=p / max(1, n),
            frac_numeric=frac_numeric,
            frac_high_card=frac_high_card,
            frac_constant=frac_constant,
            max_abs_corr_to_y=max_corr,
            mean_abs_corr_to_y=mean_corr,
            has_nan=has_nan,
        )


def suggest_configs(fp: DataFingerprint) -> Tuple[SearchConfig, FIConfig, RobustnessConfig]:
    """Rule-based suggestion. Returns (search, fi, robustness).

    Rules encode the bench learnings:
      - p>>n (p_n_ratio > 1)        : prescreen='univariate_ht', larger init_design
      - p>=1000                     : larger init_design_size, prescreen top_k cap
      - flat curve (max corr < 0.3) : one_se_max rule; convergence_tol active
      - peak curve (max corr > 0.6) : argmax rule
      - severe imbalance (<5%)      : submit_dummy_to_optimizer=False
      - high-card present           : prefer permutation-based importance
      - tiny p (<10)                : init_design_size fixed to 2

    Future: ML classifier on (fp -> winning combo) replaces the if-chain.
    """
    search_kwargs: Dict[str, Any] = {}
    fi_kwargs: Dict[str, Any] = {}
    robust_kwargs: Dict[str, Any] = {}

    # init_design_size
    if fp.n_features < 10:
        search_kwargs["init_design_size"] = 2
    elif fp.n_features >= 100:
        search_kwargs["init_design_size"] = 7
    # else: leave as 'auto'

    # prescreen for high-p
    if fp.p_n_ratio > 1.0 or fp.n_features >= 1000:
        robust_kwargs["prescreen"] = "univariate_ht"
        if fp.n_features >= 5000:
            robust_kwargs["prescreen_top_k"] = max(500, fp.n_features // 10)

    # selection rule based on signal strength (proxy via max |corr|)
    if fp.max_abs_corr_to_y < 0.3:
        # Flat curve - one_se_max default; tol convergence active
        fi_kwargs["n_features_selection_rule"] = "one_se_max"
        search_kwargs["convergence_tol"] = 1e-3
    elif fp.max_abs_corr_to_y > 0.6:
        # Clear signal peak - use argmax for parsimony
        fi_kwargs["n_features_selection_rule"] = "argmax"

    # imbalanced binary on accuracy-style: do not submit dummy
    if fp.target_type == "binary" and fp.target_imbalance < 0.05:
        search_kwargs["submit_dummy_to_optimizer"] = False

    # FI decay for long runs (p>=50 implies user likely runs many iters)
    if fp.n_features >= 50:
        fi_kwargs["fi_decay_rate"] = 0.05

    # NaN-in-X warning suggests permutation rather than coef path
    if fp.has_nan:
        fi_kwargs["importance_getter"] = "permutation"

    # High-cardinality features biases tree importance -> permutation
    if fp.frac_high_card > 0.1:
        fi_kwargs["importance_getter"] = "permutation"

    return (
        SearchConfig(**search_kwargs),
        FIConfig(**fi_kwargs),
        RobustnessConfig(**robust_kwargs),
    )


def explain_suggestion(fp: DataFingerprint) -> str:
    """Human-readable trace of why each knob was picked. For ``auto_tune_decision_``."""
    lines = [
        (f"DataFingerprint: n={fp.n_rows}, p={fp.n_features}, p/n={fp.p_n_ratio:.3f}, "
        f"target={fp.target_type}, imbalance={fp.target_imbalance:.3f}, "
        f"max|corr|={fp.max_abs_corr_to_y:.3f}, mean|corr|={fp.mean_abs_corr_to_y:.3f}, "
        f"frac_numeric={fp.frac_numeric:.2f}, frac_high_card={fp.frac_high_card:.2f}, "
        f"frac_constant={fp.frac_constant:.2f}, has_nan={fp.has_nan}"),
    ]
    rules: list = []
    if fp.n_features < 10:
        rules.append("p<10 -> init_design_size=2")
    elif fp.n_features >= 100:
        rules.append("p>=100 -> init_design_size=7")
    if fp.p_n_ratio > 1.0 or fp.n_features >= 1000:
        rules.append("p_n>1 or p>=1000 -> prescreen='univariate_ht'")
    if fp.max_abs_corr_to_y < 0.3:
        rules.append("flat curve (max|corr|<0.3) -> rule=one_se_max + convergence_tol=1e-3")
    elif fp.max_abs_corr_to_y > 0.6:
        rules.append("peak curve (max|corr|>0.6) -> rule=argmax")
    if fp.target_type == "binary" and fp.target_imbalance < 0.05:
        rules.append("imbalanced (<5%) -> submit_dummy_to_optimizer=False")
    if fp.n_features >= 50:
        rules.append("p>=50 -> fi_decay_rate=0.05")
    if fp.has_nan or fp.frac_high_card > 0.1:
        rules.append("nan/high-card -> importance_getter='permutation'")
    if not rules:
        rules.append("(no rules fired; using defaults)")
    return "\n".join(lines + [f"  - {r}" for r in rules])
