"""Scoring utilities salvaged from the legacy ``Models`` module.

Contains loss functions, scorers, a log-uniform distribution helper for
RandomizedSearchCV, and a proxy for scoring probabilistic classifier outputs.
"""

from __future__ import annotations


from typing import Callable

import numpy as np
import numba
from scipy.stats import uniform
from sklearn.metrics import make_scorer

from mlframe.metrics._numba_params import NUMBA_NJIT_PARAMS

# RMSE benefits from fastmath (associative reductions on float64) while the
# rest of mlframe.metrics keeps NUMBA_NJIT_PARAMS' fastmath=False default for
# bit-exact AUC / Brier scans. Override locally rather than mutate the shared
# dict.
_RMSE_NJIT_PARAMS = {**NUMBA_NJIT_PARAMS, "fastmath": True}


@numba.njit(**_RMSE_NJIT_PARAMS)
def _fast_rmse_kernel(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Single-pass RMSE: sum (y_true - y_pred)^2 / n then sqrt.

    Float64-only, contiguous-array fast path. Caller is responsible for the
    ``np.asarray(..., dtype=np.float64)`` cast when arrays might be other
    dtypes -- numba dispatches per dtype so a mixed-dtype call would
    re-compile, defeating the fastmath win.
    """
    n = y_true.shape[0]
    s = 0.0
    for i in range(n):
        d = y_true[i] - y_pred[i]
        s += d * d
    return float((s / n) ** 0.5)


def _check_same_shape_or_raise(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Raise ``ValueError`` when the two arrays differ in shape: the kernel reads ``y_pred[i]`` unchecked and a (N,) vs (N,1) pair would broadcast to NxN (audit 34-F8)."""
    if np.shape(y_true) != np.shape(y_pred):
        raise ValueError(f"{name}: y_true shape {np.shape(y_true)} != y_pred shape {np.shape(y_pred)}.")


def fast_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Numba single-pass RMSE. ~37x faster than np.sqrt(np.mean((y - p)**2))
    on n=100k float64 (889us -> 24us). Used by the honest-diagnostics
    bootstrap regression path where the inner loop calls RMSE 1000x per
    metric. Returns a Python float so it composes with the bootstrap
    aggregation's np.percentile + float() unchanged.

    iter595: dropped the unconditional ``dtype=np.float64`` cast. When
    y_true is integer labels (e.g. multiclass routed through the
    honest-diagnostics "regression-ish fallback" RMSE path) the cast
    allocated a fresh 100k float64 buffer on every bootstrap iter
    (~100us/call) while the kernel itself runs in ~5us. ``np.ascontiguous
    array`` without dtype is no-op for already-contiguous arrays, so
    numba dispatches the kernel on the native (int64[:], float64[:])
    signature and the per-call allocation disappears. Bench n=100k:
    int64+float64 2.41x, int32+float64 4.23x, float64+float64 1.08x
    (no harm), float64+float32 3.90x. Bit-equivalent across all dtype
    pairs (numba's mixed-dtype subtract widens to float64 same as the
    explicit cast did)."""
    _check_same_shape_or_raise("fast_rmse", y_true, y_pred)
    if np.shape(y_true)[0] == 0:
        return float("nan")  # no rows: the kernel would divide by zero; rmse_loss returns NaN here too (audit 25-F42)
    y_true = np.ascontiguousarray(y_true)
    y_pred = np.ascontiguousarray(y_pred)
    return float(_fast_rmse_kernel(y_true, y_pred))


def rmse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    _check_same_shape_or_raise("rmse_loss", y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


rmse_score = make_scorer(rmse_loss, greater_is_better=False)


def rmsle_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared logarithmic error. Negative predictions AND negative true values are clipped to 0.

    ``y_pred`` was already clipped; ``y_true`` was not, so a negative true value silently produced a NaN (or
    a numpy RuntimeWarning "invalid value encountered in log1p") with no indication the target isn't actually
    on a valid RMSLE domain. A rate-limited warning
    fires when clipping ``y_true`` actually changes a value (mirrors the numba ``fast_rmsle`` counterpart's
    own negative-row warning), since it usually signals an upstream target-scale bug worth investigating.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if (y_true < 0).any():
        import warnings

        warnings.warn(
            f"rmsle_loss: {int((y_true < 0).sum())} of {y_true.size} y_true values were negative and clipped "
            "to 0; RMSLE is defined only on non-negative targets, check that the target really is on a "
            "count / log-scale.",
            RuntimeWarning,
            stacklevel=2,
        )
    if y_true.size and bool(((y_true < 0) | (y_pred < 0)).all()):
        # Every row clipped: both sides collapse to 0 and the score would read 0.0, the best possible value, on data
        # where RMSLE is not defined at all.
        return float("nan")
    return float(np.sqrt(np.mean(np.power(np.log1p(np.clip(y_true, 0, None)) - np.log1p(np.clip(y_pred, 0, None)), 2))))


rmsle_score = make_scorer(rmsle_loss, greater_is_better=False)


class LogUniform:
    """Log-uniform continuous distribution over ``[base**a, base**b]``.

    Compatible with scipy.stats random-variable interface expected by
    ``RandomizedSearchCV``.
    """

    def __init__(self, a=-1, b=0, base=10):
        self.loc = a
        self.scale = b - a
        self.base = base

    def rvs(self, size=None, random_state=None):
        """Draw samples uniformly on the exponent, then raise ``base`` to that power, so the result is log-uniform over ``[base**a, base**b]``."""
        myuniform = uniform(loc=self.loc, scale=self.scale)
        if size is None:
            return np.power(self.base, myuniform.rvs(random_state=random_state))
        return np.power(self.base, myuniform.rvs(size=size, random_state=random_state))


def ProbaScoreProxy(y_true: np.ndarray, y_probs: np.ndarray, class_idx: int, proxied_func: Callable[..., float], **kwargs) -> float:
    """Wrap a scalar-target scorer so it can consume probability matrices.

    Passes column ``class_idx`` of ``y_probs`` to ``proxied_func(y_true, ...)``.
    """
    p = np.asarray(y_probs)
    if p.ndim != 2 or not (0 <= class_idx < p.shape[1]):
        raise ValueError(f"ProbaScoreProxy: y_probs must be 2-D with class_idx in range; got shape {p.shape}, class_idx={class_idx}")
    return proxied_func(y_true, y_probs[:, class_idx], **kwargs)
