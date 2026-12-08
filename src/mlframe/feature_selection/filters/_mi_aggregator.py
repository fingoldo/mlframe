"""Multi-estimator MI aggregators for MRMR.

Three aggregation strategies over a panel of base MI estimators
(FD, QS, MDLP, Mixed-KSG, MINE, ...):

  * **median**: robust default; takes ``median(I_1, ..., I_K)`` per pair.
    Zero theoretical guarantee but inherits the worst-case noise floor of the
    median element, not the mean -> robust to any single estimator's failure
    mode (e.g. FD's no-signal inflation).

  * **GENIE-style weighted ensemble** (Moon, Sricharan, Greenewald, Hero;
    IEEE Trans. Inf. Theory 2021; https://arxiv.org/abs/1701.08083). Solves a
    small linear system per dataset for bias-cancelling weights; achieves the
    parametric 1/N MSE rate. Strictly beats any single member in expectation.

  * **best_on_calibration**: picks the estimator with the lowest MI on a held-out
    no-signal calibration set, then uses that estimator for the actual MI
    scoring. Empirical analog of GENIE's bias cancellation.

The aggregator integrates orthogonally with MRMR via a ``mi_aggregator='...'``
knob (planned for the MRMR.__init__ wiring step).
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, Optional, Sequence

import numpy as np
from ._fe_usability_signal import _crit_np_dtype

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

# genie_mi_panel's default bias-rate fallback used to be the
# SAME constant (1/sqrt(N)) for every estimator name, making the (K+2)x(K+2) constraint matrix genie_weights
# builds EXACTLY singular by construction (the b^T constraint row becomes a scalar multiple of the 1^T row)
# - confirmed empirically (rank 4 of 5, det=0.0, LinAlgError). genie_weights then silently fell back to
# plain uniform averaging on every production call, so estimator='genie' never actually ran GENIE's
# bias-cancelling weighting - it was an expensive (~23x plug_in wall-time) way to compute a plain
# unweighted mean. Differentiate the fallback by estimator FAMILY (order of magnitude, not an exact
# asymptotic formula) so the constraint rows are no longer proportional: histogram/plug-in estimators
# (Miller-Madow-corrected FD/QS bins) have bias ~ O(1/N); k-NN estimators (Mixed-KSG, k=5 in this repo's
# panel) have bias ~ O(k/N), asymptotically smaller for fixed k as N grows. Matched by SUBSTRING so any
# future estimator name containing "ksg"/"knn" still gets the k-NN-family rate without an exact-name list.
_GENIE_KNN_NAME_MARKERS = ("ksg", "knn")


def _genie_default_bias_rate(name: str, n: int) -> float:
    """Family-differentiated default bias-rate fallback for ``genie_mi_panel`` (see module-level note)."""
    _n = max(int(n), 1)
    if any(marker in name.lower() for marker in _GENIE_KNN_NAME_MARKERS):
        return 5.0 / _n
    return 1.0 / _n


# =============================================================================
# Median aggregator (zero-cost robust default)
# =============================================================================


def median_mi(estimates: Sequence[float]) -> float:
    """Take the median of K MI estimates. Robust to outliers (e.g. FD's noise floor)."""
    arr = np.asarray([e for e in estimates if e is not None and np.isfinite(e)], dtype=_crit_np_dtype())
    if arr.size == 0:
        return 0.0
    return float(np.median(arr))


def median_mi_panel(x: np.ndarray, y: np.ndarray, estimators: Dict[str, Callable[[np.ndarray, np.ndarray], float]]) -> float:
    """Apply each estimator to (x, y) and return the median of the K MI scores."""
    scores = []
    for name, est in estimators.items():
        try:
            scores.append(float(est(x, y)))
        except Exception as exc:  # noqa: PERF203 - per-iteration fault isolation is intentional, not a hoisting candidate
            log_throttle(logger, "mi_agg_median_panel_estimator_failed", logging.WARNING, "median_mi_panel: estimator %r failed: %r", name, exc)
    return median_mi(scores)


# =============================================================================
# GENIE weighted ensemble (Moon 2021)
# =============================================================================


def genie_weights(estimator_bias_rates: Sequence[float], estimator_variance: Sequence[float], ridge: float = 1e-6) -> np.ndarray:
    """Solve for GENIE bias-cancelling weights.

    Given K estimators with known analytical bias rates ``b_k(N)`` (e.g. KSG
    bias goes as ``1/N``, plug-in goes as ``M/N`` for some M) and variance
    proxies, solve:

        minimize  sum_k w_k^2 * var_k   s.t.  sum_k w_k = 1  and  sum_k w_k * b_k = 0

    Closed-form Lagrangian solution; ``ridge`` is added to the variance diagonal only (the bias and
    sum constraint rows are not regularised), so nearly collinear biases can still give a nearly
    singular system and large opposite-sign weights; only an exactly singular system falls back to uniform.

    Args:
        estimator_bias_rates: known bias-rate signatures per estimator (K,).
        estimator_variance: variance proxies per estimator (K,).
        ridge: small term added to the variance diagonal (keeps the variance block positive definite).

    Returns:
        weights of shape (K,), summing to 1.
    """
    b = np.asarray(estimator_bias_rates, dtype=_crit_np_dtype()).ravel()
    v = np.asarray(estimator_variance, dtype=_crit_np_dtype()).ravel()
    K = b.size
    if K == 0:
        return np.array([], dtype=_crit_np_dtype())
    if K == 1:
        return np.array([1.0], dtype=_crit_np_dtype())
    # System: [V + ridge*I | b | 1] * [w; lam1; lam2] = [0; 0; 1]
    # i.e. minimize w^T diag(v) w  s.t.  b^T w = 0,  1^T w = 1
    V = np.diag(v + ridge)
    A = np.block([
        [V,                      b.reshape(-1, 1), np.ones((K, 1))],
        [b.reshape(1, -1),       np.zeros((1, 1)), np.zeros((1, 1))],
        [np.ones((1, K)),        np.zeros((1, 1)), np.zeros((1, 1))],
    ])
    rhs = np.zeros(K + 2)
    rhs[-1] = 1.0
    try:
        sol = np.linalg.solve(A, rhs)
        w = sol[:K]
    except np.linalg.LinAlgError:
        # Singular: fall back to uniform.
        w = np.ones(K) / K
    return w


def genie_aggregate(estimates: Sequence[float], weights: np.ndarray) -> float:
    """Combine K MI estimates with GENIE weights."""
    arr = np.asarray(estimates, dtype=_crit_np_dtype()).ravel()
    w = np.asarray(weights, dtype=_crit_np_dtype()).ravel()
    if arr.size != w.size:
        raise ValueError(f"estimates ({arr.size}) and weights ({w.size}) size mismatch")
    return float((arr * w).sum())


def genie_mi_panel(x: np.ndarray, y: np.ndarray,
                    estimators: Dict[str, Callable[[np.ndarray, np.ndarray], float]],
                    bias_rates: Optional[Dict[str, float]] = None,
                    variances: Optional[Dict[str, float]] = None,
                    floor_at_zero: bool = True) -> float:
    """Run a panel of K estimators on (x, y) then combine via GENIE weights.

    If ``bias_rates`` / ``variances`` are not provided, default to (
     - see ``_genie_default_bias_rate``'s module-level note for why a single shared
    constant across all estimators made the constraint system exactly singular):
        bias_rate = 5/N for a k-NN-family estimator name (substring "ksg"/"knn"), else 1/N
        variance = 1.0 (uniform)
    An approximation of each family's real asymptotic bias ORDER, not an exact per-estimator formula -
    good enough to break the degenerate proportionality that silently collapsed GENIE to a plain
    unweighted mean on every call. Pass explicit ``bias_rates``/``variances`` for the real analytical
    values when known.
    """
    estimates = []
    bias = []
    var = []
    n = x.size
    for name, est in estimators.items():
        try:
            mi = float(est(x, y))
        except Exception as exc:
            log_throttle(logger, "mi_agg_genie_panel_failed", logging.WARNING, "genie_mi_panel: %r failed: %r", name, exc)
            continue
        if not np.isfinite(mi):
            log_throttle(logger, "mi_agg_genie_panel_nonfinite", logging.WARNING, "genie_mi_panel: %r returned a non-finite MI (%r); dropped from the ensemble", name, mi)
            continue
        estimates.append(mi)
        bias.append((bias_rates or {}).get(name, _genie_default_bias_rate(name, n)))
        var.append((variances or {}).get(name, 1.0))
    if not estimates:
        return 0.0
    w = genie_weights(bias, var)
    out = genie_aggregate(estimates, w)
    if floor_at_zero:
        out = max(0.0, out)
    return out


# =============================================================================
# Calibration-based picker
# =============================================================================


def best_on_calibration_mi(
    x: np.ndarray, y: np.ndarray,
    estimators: Dict[str, Callable[[np.ndarray, np.ndarray], float]],
    calibration_data: Optional[np.ndarray] = None,
    calibration_target: Optional[np.ndarray] = None,
    seed: int = 0,
) -> float:
    """Empirical bias-calibration aggregator. Runs each estimator on a known
    no-signal calibration draw (or generates one via permutation), picks the
    estimator with the smallest calibration MI, then uses THAT estimator on
    the actual (x, y).
    """
    rng = np.random.default_rng(int(seed))
    if calibration_data is None or calibration_target is None:
        # Generate no-signal calibration: shuffle y.
        calibration_data = x.copy()
        calibration_target = rng.permutation(y)
    best_estimator: Optional[str] = None
    best_floor = np.inf
    for name, est in estimators.items():
        try:
            cal_mi = float(est(calibration_data, calibration_target))
        except Exception as exc:
            log_throttle(logger, "mi_agg_best_on_calibration_failed", logging.WARNING, "best_on_calibration: %r failed cal: %r", name, exc)
            continue
        if cal_mi < best_floor:
            best_floor = cal_mi
            best_estimator = name
    if best_estimator is None:
        return 0.0
    try:
        return float(estimators[best_estimator](x, y))
    except Exception as exc:
        logger.warning("best_on_calibration: chosen estimator %r failed on (x, y): %r", best_estimator, exc)
        return 0.0


__all__ = [
    "median_mi", "median_mi_panel",
    "genie_weights", "genie_aggregate", "genie_mi_panel",
    "best_on_calibration_mi",
]
