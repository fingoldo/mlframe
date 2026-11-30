"""Regression metrics for ``mlframe.metrics.core`` -- numba-accelerated drop-ins for sklearn.

Split out from ``core.py`` to keep that file below the 1k-line monolith
threshold. Behaviour preserved bit-for-bit; every moved symbol is
re-exported from ``core`` so existing
``from mlframe.metrics.core import fast_mean_squared_error`` (and the
other moved names) imports continue to work.

What lives here:
  - 1-D unweighted seq/par kernels: ``_fast_mae_*``, ``_fast_mse_*``,
    ``_fast_max_error_seq``, ``_fast_r2_score_*``, ``_fast_r2_variance_seq``.
  - 1-D weighted seq/par kernels: ``_fast_mae_weighted_*``,
    ``_fast_mse_weighted_*``, ``_fast_r2_score_weighted_*``.
  - Multioutput aggregation helpers: ``_aggregate_multioutput``, ``_to_2d``.
  - Public wrappers: ``fast_mean_absolute_error``,
    ``fast_mean_squared_error``, ``fast_root_mean_squared_error``,
    ``fast_max_error``, ``fast_r2_score``.
  - Fused 2-pass block: ``_fused_regression_pass1_*``,
    ``_fused_regression_pass2_*``, ``fast_regression_metrics_block``.

Speedups vs sklearn at N=1M:
  MAE   17x  | MSE   15x  | RMSE  same as MSE | max_error 6x | R2 23x
Speedup of the fused block vs 4 separate kernel calls:
  N=10k: 3.3x | N=500k: 2.8x | N=5M: 3.4x.

sklearn input-validation overhead dominates these tiny reductions: at
N=1M, sklearn's ``mean_absolute_error`` takes 12 ms while the numba
kernel does the same work in ~1.5 ms (8x). Adding parallel=True drops
it further to 0.7 ms (17x over sklearn).

Full sklearn signature support:
  - 1-D and 2-D ``y_true`` / ``y_pred`` (multioutput).
  - ``sample_weight`` (1-D weights, broadcast across outputs).
  - ``multioutput`` in ``'raw_values'``, ``'uniform_average'``, an
    array of per-output weights, or (R² only) ``'variance_weighted'``.

1-D unweighted is the fastest path (single numba kernel call). 2-D
multioutput loops per column inside Python (M is typically small).
Weighted variants use a separate numba kernel.
"""
from __future__ import annotations

from typing import Dict, Optional, Union


import numpy as np
import numba

from .._numba_params import NUMBA_NJIT_PARAMS, _PARALLEL_REDUCTION_THRESHOLD, _check_equal_length
from mlframe.utils.env_flags import env_int
from mlframe.utils.array_shape import length_of

# Max-error gets its own (higher) crossover: the prange ``max`` reduction carries more per-launch overhead than the ``+=``
# reductions of MAE/MSE/R2, so it only nets positive at large n (~2-4x at 5-10M, a wash below ~1M -- bench
# bench_fast_max_error_par_iter130.py). Conservative 5M default; override per-host via the env var.
_MAX_ERROR_PAR_THRESHOLD: int = env_int("MLFRAME_MAX_ERROR_PAR_THRESHOLD", 5000000, minimum=0)


# ---------- 1-D unweighted ----------


def _check_weights_length(w: np.ndarray, y_true) -> None:
    """Raise when ``sample_weight`` does not have one entry per row of ``y_true``.

    The kernels index the weight array with bounds checking off, so a short weight vector read past its buffer and returned garbage.
    Plain Python, called from the wrappers: ``length_of`` is not numba-typable, so the njit decorator this function once carried made every weighted
    call fail to compile.
    """
    n = int(length_of(y_true))
    if w.shape[0] != n:
        raise ValueError(f"sample_weight has {w.shape[0]} entries for {n} rows")


@numba.njit(**NUMBA_NJIT_PARAMS)
def _fast_mae_seq(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Sequential (single-thread) MAE kernel: mean of ``|y_true - y_pred|``. Wins over the parallel variant below ``_PARALLEL_REDUCTION_THRESHOLD``, where prange spawn overhead dominates."""
    n = len(y_true)
    s = 0.0
    for i in range(n):
        s += abs(y_true[i] - y_pred[i])
    return s / n


@numba.njit(**NUMBA_NJIT_PARAMS, parallel=True)
def _fast_mae_par(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Parallel (``prange``) MAE kernel, same computation as :func:`_fast_mae_seq`. Wins at large n where per-thread work amortises the spawn overhead."""
    n = len(y_true)
    s = 0.0
    for i in numba.prange(n):
        s += abs(y_true[i] - y_pred[i])
    return s / n


@numba.njit(**NUMBA_NJIT_PARAMS)
def _fast_mse_seq(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Sequential (single-thread) MSE kernel: mean of squared residuals."""
    n = len(y_true)
    s = 0.0
    for i in range(n):
        d = y_true[i] - y_pred[i]
        s += d * d
    return s / n


@numba.njit(**NUMBA_NJIT_PARAMS, parallel=True)
def _fast_mse_par(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Parallel (``prange``) MSE kernel, same computation as :func:`_fast_mse_seq`."""
    n = len(y_true)
    s = 0.0
    for i in numba.prange(n):
        d = y_true[i] - y_pred[i]
        s += d * d
    return s / n


@numba.njit(**NUMBA_NJIT_PARAMS)
def _fast_max_error_seq(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Sequential (single-thread) max-error kernel: ``max(|y_true - y_pred|)``."""
    n = len(y_true)
    m = 0.0
    for i in range(n):
        d = abs(y_true[i] - y_pred[i])
        if d > m or d != d:  # a NaN residual makes the maximum NaN, as it does for MAE/MSE
            m = d
    return m


@numba.njit(**NUMBA_NJIT_PARAMS, parallel=True)
def _fast_max_error_par(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Parallel (``prange``) max-error kernel, bit-identical to :func:`_fast_max_error_seq`.

    # ``max`` of |diff| is an order-invariant comparison reduction: numba recognises the ``m = max(m, ...)`` form as a
    # prange reduction, and max has no FP reordering (only > comparisons), so this is BIT-IDENTICAL to the serial scan.
    """
    n = len(y_true)
    m = 0.0
    n_nan = 0  # integer sum reduction: ``max(m, nan)`` drops a NaN residual, so count them and propagate NaN as the seq kernel does (audit 34-F5)
    for i in numba.prange(n):
        d = abs(y_true[i] - y_pred[i])
        m = max(m, d)
        if d != d:
            n_nan += 1
    if n_nan > 0:
        return np.nan
    return m


@numba.njit(**NUMBA_NJIT_PARAMS)
def _fast_r2_score_seq(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Two-pass: mean of y_true, then SS_res and SS_tot."""
    n = len(y_true)
    ymean = 0.0
    for i in range(n):
        ymean += y_true[i]
    ymean /= n
    ss_res = 0.0
    ss_tot = 0.0
    for i in range(n):
        d_res = y_true[i] - y_pred[i]
        d_tot = y_true[i] - ymean
        ss_res += d_res * d_res
        ss_tot += d_tot * d_tot
    if ss_tot == 0.0:
        # sklearn convention for constant y_true: 1.0 for a perfect fit (ss_res==0), else 0.0 -- NOT a flat
        # 0.0 always, which silently returns 0.0 even for a perfect fit.
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


@numba.njit(**NUMBA_NJIT_PARAMS, parallel=True)
def _fast_r2_score_par(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Parallel (``prange``) two-pass R2 kernel, same computation as :func:`_fast_r2_score_seq`."""
    n = len(y_true)
    ymean = 0.0
    for i in numba.prange(n):
        ymean += y_true[i]
    ymean /= n
    ss_res = 0.0
    ss_tot = 0.0
    for i in numba.prange(n):
        d_res = y_true[i] - y_pred[i]
        d_tot = y_true[i] - ymean
        ss_res += d_res * d_res
        ss_tot += d_tot * d_tot
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


@numba.njit(**NUMBA_NJIT_PARAMS)
def _fast_r2_variance_seq(y_true: np.ndarray) -> float:
    """SS_tot for r2_variance_weighted multioutput aggregation."""
    n = len(y_true)
    ymean = 0.0
    for i in range(n):
        ymean += y_true[i]
    ymean /= n
    ss = 0.0
    for i in range(n):
        d = y_true[i] - ymean
        ss += d * d
    return ss


# ---------- 1-D weighted ----------


@numba.njit(**NUMBA_NJIT_PARAMS)
def _fast_mae_weighted_seq(y_true, y_pred, w):
    """Sequential (single-thread) sample-weighted MAE kernel: ``sum(w*|res|) / sum(w)``; NaN when total weight is non-positive."""
    n = len(y_true)
    s = 0.0
    wsum = 0.0
    for i in range(n):
        s += abs(y_true[i] - y_pred[i]) * w[i]
        wsum += w[i]
    if wsum <= 0.0:
        return np.nan
    return s / wsum


@numba.njit(**NUMBA_NJIT_PARAMS, parallel=True)
def _fast_mae_weighted_par(y_true, y_pred, w):
    """Parallel (``prange``) sample-weighted MAE kernel, same computation as :func:`_fast_mae_weighted_seq`."""
    n = len(y_true)
    s = 0.0
    wsum = 0.0
    for i in numba.prange(n):
        s += abs(y_true[i] - y_pred[i]) * w[i]
        wsum += w[i]
    if wsum <= 0.0:
        return np.nan
    return s / wsum


@numba.njit(**NUMBA_NJIT_PARAMS)
def _fast_mse_weighted_seq(y_true, y_pred, w):
    """Sequential (single-thread) sample-weighted MSE kernel: ``sum(w*res^2) / sum(w)``; NaN when total weight is non-positive."""
    n = len(y_true)
    s = 0.0
    wsum = 0.0
    for i in range(n):
        d = y_true[i] - y_pred[i]
        s += d * d * w[i]
        wsum += w[i]
    if wsum <= 0.0:
        return np.nan
    return s / wsum


@numba.njit(**NUMBA_NJIT_PARAMS, parallel=True)
def _fast_mse_weighted_par(y_true, y_pred, w):
    """Parallel (``prange``) sample-weighted MSE kernel, same computation as :func:`_fast_mse_weighted_seq`."""
    n = len(y_true)
    s = 0.0
    wsum = 0.0
    for i in numba.prange(n):
        d = y_true[i] - y_pred[i]
        s += d * d * w[i]
        wsum += w[i]
    if wsum <= 0.0:
        return np.nan
    return s / wsum


@numba.njit(**NUMBA_NJIT_PARAMS)
def _fast_r2_score_weighted_seq(y_true, y_pred, w):
    """Sequential (single-thread) sample-weighted two-pass R2 kernel: weighted mean of ``y_true``, then weighted SS_res/SS_tot; NaN when total weight is non-positive."""
    n = len(y_true)
    ymean = 0.0
    wsum = 0.0
    for i in range(n):
        ymean += y_true[i] * w[i]
        wsum += w[i]
    if wsum <= 0.0:
        return np.nan
    ymean /= wsum
    ss_res = 0.0
    ss_tot = 0.0
    for i in range(n):
        d_res = y_true[i] - y_pred[i]
        d_tot = y_true[i] - ymean
        ss_res += d_res * d_res * w[i]
        ss_tot += d_tot * d_tot * w[i]
    if ss_tot == 0.0:
        # sklearn convention: see _fast_r2_score_seq's comment above.
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


@numba.njit(**NUMBA_NJIT_PARAMS, parallel=True)
def _fast_r2_score_weighted_par(y_true, y_pred, w):
    """Parallel (``prange``) sample-weighted two-pass R2 kernel, same computation as :func:`_fast_r2_score_weighted_seq`."""
    n = len(y_true)
    ymean = 0.0
    wsum = 0.0
    for i in numba.prange(n):
        ymean += y_true[i] * w[i]
        wsum += w[i]
    if wsum <= 0.0:
        return np.nan
    ymean /= wsum
    ss_res = 0.0
    ss_tot = 0.0
    for i in numba.prange(n):
        d_res = y_true[i] - y_pred[i]
        d_tot = y_true[i] - ymean
        ss_res += d_res * d_res * w[i]
        ss_tot += d_tot * d_tot * w[i]
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


# ---------- multioutput aggregation ----------


def _aggregate_multioutput(values: np.ndarray, multioutput) -> Union[float, np.ndarray]:
    """Apply sklearn's ``multioutput`` aggregation to a per-output values array.

    - ``'raw_values'`` -> ``values`` unchanged.
    - ``'uniform_average'`` -> ``np.mean(values)``.
    - array-like -> ``np.average(values, weights=multioutput)``.
    - other strings / inputs -> ValueError.
    """
    # Type check FIRST: ``multioutput == "raw_values"`` on an ndarray
    # broadcasts and raises 'ambiguous truth value'. Handle the
    # array-weights path before any string compare.
    if isinstance(multioutput, (np.ndarray, list, tuple)):
        return float(np.average(values, weights=np.asarray(multioutput, dtype=np.float64)))
    if multioutput == "raw_values":
        return values
    if multioutput == "uniform_average":
        return float(values.mean())
    raise ValueError(f"multioutput must be 'raw_values', 'uniform_average', or an array; got {multioutput!r}")


def _to_2d(arr: np.ndarray) -> np.ndarray:
    """Promote ``(N,)`` to ``(N, 1)``; pass-through ``(N, M)``."""
    if arr.ndim == 1:
        return arr[:, np.newaxis]
    return arr


# ---------- public wrappers ----------


def _check_same_ndim(yt: np.ndarray, yp: np.ndarray) -> None:
    """Raise sklearn's error for a 1-D/2-D mismatch; the per-row njit kernels would otherwise die with an opaque numba TypingError."""
    if yt.ndim != yp.ndim or (yt.ndim == 2 and yt.shape[1] != yp.shape[1]):
        raise ValueError(f"y_true and y_pred have different number of output ({yt.shape} vs {yp.shape})")


def fast_mean_absolute_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    multioutput: Union[str, np.ndarray] = "uniform_average",
) -> float | np.ndarray:
    """Drop-in for ``sklearn.metrics.mean_absolute_error``.

    Faster than sklearn (17× at N=1M) while supporting the full sklearn
    signature: ``sample_weight`` (1-D, broadcast across outputs) and
    ``multioutput`` in ``{'raw_values', 'uniform_average'}`` or an
    array of per-output weights.
    """
    _check_equal_length(y_true, y_pred)
    yt = np.ascontiguousarray(np.asarray(y_true), dtype=np.float64)
    yp = np.ascontiguousarray(np.asarray(y_pred), dtype=np.float64)
    _check_same_ndim(yt, yp)
    if yt.shape[0] == 0:  # sklearn parity: raise on empty rather than the njit kernel's silent 0/0 -> NaN.
        raise ValueError(f"Found array with 0 sample(s) (shape={yt.shape}) while a minimum of 1 is required.")
    if sample_weight is not None:
        w = np.ascontiguousarray(np.asarray(sample_weight), dtype=np.float64)
        _check_weights_length(w, y_true)
    else:
        w = None

    if yt.ndim == 1:
        n = yt.shape[0]
        if w is None:
            return float(_fast_mae_par(yt, yp) if n >= _PARALLEL_REDUCTION_THRESHOLD else _fast_mae_seq(yt, yp))
        return float(_fast_mae_weighted_par(yt, yp, w) if n >= _PARALLEL_REDUCTION_THRESHOLD else _fast_mae_weighted_seq(yt, yp, w))

    yt2 = _to_2d(yt)
    yp2 = _to_2d(yp)
    n = yt2.shape[0]
    M = yt2.shape[1]
    per_out = np.empty(M, dtype=np.float64)
    use_par = n >= _PARALLEL_REDUCTION_THRESHOLD
    for j in range(M):
        col_yt = np.ascontiguousarray(yt2[:, j])
        col_yp = np.ascontiguousarray(yp2[:, j])
        if w is None:
            per_out[j] = _fast_mae_par(col_yt, col_yp) if use_par else _fast_mae_seq(col_yt, col_yp)
        else:
            per_out[j] = _fast_mae_weighted_par(col_yt, col_yp, w) if use_par else _fast_mae_weighted_seq(col_yt, col_yp, w)
    return _aggregate_multioutput(per_out, multioutput)


def fast_mean_squared_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    multioutput: Union[str, np.ndarray] = "uniform_average",
) -> float | np.ndarray:
    """Drop-in for ``sklearn.metrics.mean_squared_error``. 15× faster at
    N=1M with full sample_weight + multioutput support."""
    _check_equal_length(y_true, y_pred)
    yt = np.ascontiguousarray(np.asarray(y_true), dtype=np.float64)
    yp = np.ascontiguousarray(np.asarray(y_pred), dtype=np.float64)
    _check_same_ndim(yt, yp)
    if yt.shape[0] == 0:  # sklearn parity: raise on empty rather than the njit kernel's silent 0/0 -> NaN.
        raise ValueError(f"Found array with 0 sample(s) (shape={yt.shape}) while a minimum of 1 is required.")
    if sample_weight is not None:
        w = np.ascontiguousarray(np.asarray(sample_weight), dtype=np.float64)
        _check_weights_length(w, y_true)
    else:
        w = None

    if yt.ndim == 1:
        n = yt.shape[0]
        if w is None:
            return float(_fast_mse_par(yt, yp) if n >= _PARALLEL_REDUCTION_THRESHOLD else _fast_mse_seq(yt, yp))
        return float(_fast_mse_weighted_par(yt, yp, w) if n >= _PARALLEL_REDUCTION_THRESHOLD else _fast_mse_weighted_seq(yt, yp, w))

    yt2 = _to_2d(yt)
    yp2 = _to_2d(yp)
    n = yt2.shape[0]
    M = yt2.shape[1]
    per_out = np.empty(M, dtype=np.float64)
    use_par = n >= _PARALLEL_REDUCTION_THRESHOLD
    for j in range(M):
        col_yt = np.ascontiguousarray(yt2[:, j])
        col_yp = np.ascontiguousarray(yp2[:, j])
        if w is None:
            per_out[j] = _fast_mse_par(col_yt, col_yp) if use_par else _fast_mse_seq(col_yt, col_yp)
        else:
            per_out[j] = _fast_mse_weighted_par(col_yt, col_yp, w) if use_par else _fast_mse_weighted_seq(col_yt, col_yp, w)
    return _aggregate_multioutput(per_out, multioutput)


def fast_root_mean_squared_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    multioutput: Union[str, np.ndarray] = "uniform_average",
) -> float | np.ndarray:
    """Drop-in for ``sklearn.metrics.root_mean_squared_error``.

    Computes per-output RMSE = sqrt(MSE) BEFORE aggregating
    (``raw_values`` returns per-output RMSEs; ``uniform_average``
    averages them after sqrt). Matches sklearn's behaviour exactly.
    """
    if isinstance(multioutput, str) and multioutput == "raw_values":
        per_out_mse = fast_mean_squared_error(
            y_true, y_pred, sample_weight=sample_weight, multioutput="raw_values",
        )
        return np.asarray(np.sqrt(np.atleast_1d(per_out_mse)))
    # For aggregated forms, sklearn computes per-output RMSE then averages.
    per_out_mse = np.atleast_1d(
        fast_mean_squared_error(
            y_true, y_pred, sample_weight=sample_weight, multioutput="raw_values",
        )
    )
    per_out_rmse = np.sqrt(per_out_mse)
    return _aggregate_multioutput(per_out_rmse, multioutput)


def fast_max_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    multioutput: Union[str, np.ndarray] = "uniform_average",
) -> float | np.ndarray:
    """Drop-in for ``sklearn.metrics.max_error``. ~6× faster at N=1M.

    sklearn's ``max_error`` raises on multioutput input; we extend with
    ``multioutput`` support (default ``'uniform_average'`` returns the mean of the
    per-output maxima, like every sibling regression metric; ``'raw_values'`` returns the per-output max). ``sample_weight`` does NOT apply to max-error (max is max).
    """
    _check_equal_length(y_true, y_pred)
    yt = np.ascontiguousarray(np.asarray(y_true), dtype=np.float64)
    yp = np.ascontiguousarray(np.asarray(y_pred), dtype=np.float64)
    _check_same_ndim(yt, yp)
    if yt.shape[0] == 0:  # sklearn parity: raise on empty rather than the njit kernel's silent reduction -> NaN.
        raise ValueError(f"Found array with 0 sample(s) (shape={yt.shape}) while a minimum of 1 is required.")
    if yt.ndim == 1:
        n = yt.shape[0]
        return float(_fast_max_error_par(yt, yp) if n >= _MAX_ERROR_PAR_THRESHOLD else _fast_max_error_seq(yt, yp))
    yt2 = _to_2d(yt)
    yp2 = _to_2d(yp)
    M = yt2.shape[1]
    n_rows = yt2.shape[0]
    use_par = n_rows >= _MAX_ERROR_PAR_THRESHOLD
    per_out = np.empty(M, dtype=np.float64)
    for j in range(M):
        col_yt = np.ascontiguousarray(yt2[:, j])
        col_yp = np.ascontiguousarray(yp2[:, j])
        per_out[j] = _fast_max_error_par(col_yt, col_yp) if use_par else _fast_max_error_seq(col_yt, col_yp)
    return _aggregate_multioutput(per_out, multioutput)


def _r2_column_ss_tot(col_yt: np.ndarray, w: Optional[np.ndarray], wsum: float) -> float:
    """Total sum of squares of one y_true column for the variance-weighted R2 average (weighted when ``w`` is given; ``wsum`` is ``w.sum()``)."""
    if w is None:
        return float(_fast_r2_variance_seq(col_yt))
    # sample_weight summing to zero (zero-weighted excluded fold rows) would divide by 0 here BEFORE the ss_tots.sum()==0 degenerate guard could observe it.
    if wsum <= 0.0:
        return 0.0
    wmean = float((col_yt * w).sum() / wsum)
    return float(((col_yt - wmean) ** 2 * w).sum())


def fast_r2_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    multioutput: Union[str, np.ndarray] = "uniform_average",
) -> float | np.ndarray:
    """Drop-in for ``sklearn.metrics.r2_score``. 23× faster at N=1M with
    full sample_weight + multioutput support, including
    ``'variance_weighted'`` aggregation."""
    _check_equal_length(y_true, y_pred)
    yt = np.ascontiguousarray(np.asarray(y_true), dtype=np.float64)
    yp = np.ascontiguousarray(np.asarray(y_pred), dtype=np.float64)
    _check_same_ndim(yt, yp)
    if yt.shape[0] == 0:  # sklearn parity: raise on empty rather than the njit kernel's silent 0/0 -> NaN.
        raise ValueError(f"Found array with 0 sample(s) (shape={yt.shape}) while a minimum of 1 is required.")
    if sample_weight is not None:
        w = np.ascontiguousarray(np.asarray(sample_weight), dtype=np.float64)
        _check_weights_length(w, y_true)
    else:
        w = None

    if yt.ndim == 1:
        n = yt.shape[0]
        if w is None:
            return float(_fast_r2_score_par(yt, yp) if n >= _PARALLEL_REDUCTION_THRESHOLD else _fast_r2_score_seq(yt, yp))
        return float(_fast_r2_score_weighted_par(yt, yp, w) if n >= _PARALLEL_REDUCTION_THRESHOLD else _fast_r2_score_weighted_seq(yt, yp, w))

    yt2 = _to_2d(yt)
    yp2 = _to_2d(yp)
    n = yt2.shape[0]
    M = yt2.shape[1]
    per_out = np.empty(M, dtype=np.float64)
    use_par = n >= _PARALLEL_REDUCTION_THRESHOLD
    variance_weighted = isinstance(multioutput, str) and multioutput == "variance_weighted"
    ss_tots = np.empty(M, dtype=np.float64) if variance_weighted else None
    # sum(w) does not depend on the output column; computed once, not once per column (17-F18).
    wsum = float(w.sum()) if (variance_weighted and w is not None) else 0.0
    for j in range(M):
        col_yt = np.ascontiguousarray(yt2[:, j])
        col_yp = np.ascontiguousarray(yp2[:, j])
        if w is None:
            per_out[j] = _fast_r2_score_par(col_yt, col_yp) if use_par else _fast_r2_score_seq(col_yt, col_yp)
        else:
            per_out[j] = _fast_r2_score_weighted_par(col_yt, col_yp, w) if use_par else _fast_r2_score_weighted_seq(col_yt, col_yp, w)
        if ss_tots is not None:
            # The variance weights reuse the column copy made above instead of copying every column a second time.
            ss_tots[j] = _r2_column_ss_tot(col_yt, w, wsum)

    if ss_tots is not None:
        # Per-output variance of y_true (weighted if w supplied).
        if ss_tots.sum() == 0.0:
            # Degenerate: every output is constant, so there is no weight to average with. Each output's own score already follows
            # sklearn (1.0 for a zero residual, 0.0 otherwise); the earlier constant 0.0 scored a perfect fit as 0.
            return float(np.mean(per_out))
        return float(np.average(per_out, weights=ss_tots))

    return _aggregate_multioutput(per_out, multioutput)


# ---------- fused MAE / RMSE / MaxError / R^2 (single-pass over data) ----------
#
# 4 separate ``fast_*`` kernel calls hit RAM 4-5 times for the same
# (y_true, y_pred) arrays. The regression-reporting block at
# ``_reporting.py:report_regression_model_perf`` always computes ALL FOUR
# of these on the same arrays at the same call site, so fusing them into
# a single 2-pass kernel (1 pass for sum_abs/sum_sqr/max_abs/sum_y, 1 pass
# for centred SS_tot) gives the same numeric result with 2.3-3.4x speedup.
# A single-pass Welford fold (``_fused_regression_welford_*``) is also
# implemented but ran SLOWER e2e at N=10M (the serial-dependency per-element
# division beats the saved sequential memory read on this HW) -- see the
# bench-attempt-rejected note at the dispatch site; the two-pass path stays
# default. The Welford kernels are kept for re-test on bandwidth-bound HW.
#
# Numerical notes:
# - SS_tot is the CENTRED sum-of-squares, NOT the algebraic identity
#   ``sum_y_sq - n*y_mean^2`` -- that identity catastrophically cancels
#   on float64 when y has a large mean (y_mean=11500 produced 250-unit
#   drift in R^2 vs sklearn).
# - max_abs reduction inside ``numba.prange`` is RACY -- numba's auto-
#   reduction only handles SUM-style ops safely. We use the explicit
#   per-thread-accumulator pattern (one array slot per thread, serial
#   reduce after the parallel block).
# - The parallel kernel falls back to a sequential variant below
#   ``_PARALLEL_REDUCTION_THRESHOLD`` rows (the parallel kernel's per-
#   thread setup overhead would dominate the work otherwise).
#
# Bench (``mlframe.metrics._benchmarks.bench_fused_regression_metrics``):
#   N=10k:   sep=0.10ms  fused=0.03ms (3.3x)  max_diff=0
#   N=500k:  sep=2.1ms   fused=0.7ms  (2.8x)  max_diff=1e-13
#   N=5M:    sep=18.9ms  fused=5.5ms  (3.4x)  max_diff=0


@numba.njit(**NUMBA_NJIT_PARAMS)
def _fused_regression_pass1_seq(y_true: np.ndarray, y_pred: np.ndarray):
    """Pass 1 of the fused regression-metrics kernel (sequential).

    Returns ``(sum_abs_err, sum_sqr_err, max_abs_err, sum_y_true)`` so
    the caller can derive MAE / RMSE / MaxError and the y_true mean from
    a single walk over both arrays. SS_tot for R^2 lands in a stable
    second pass once the mean is known.
    """
    n = y_true.shape[0]
    sum_abs = 0.0
    sum_sqr = 0.0
    max_abs = 0.0
    sum_y = 0.0
    for i in range(n):
        err = y_true[i] - y_pred[i]
        abs_err = err if err >= 0.0 else -err
        sum_abs += abs_err
        sum_sqr += err * err
        if abs_err > max_abs or abs_err != abs_err:  # a NaN residual makes the maximum NaN, as it does for MAE/MSE
            max_abs = abs_err
        sum_y += y_true[i]
    return sum_abs, sum_sqr, max_abs, sum_y


@numba.njit(**NUMBA_NJIT_PARAMS, parallel=True)
def _fused_regression_pass1_par(y_true: np.ndarray, y_pred: np.ndarray, n_threads: int):
    """Pass 1 of the fused regression-metrics kernel (parallel, per-thread
    accumulators). See module-level rationale on the racy ``max`` reduction
    -- this is the explicit per-thread pattern that sidesteps it.

    ``n_threads`` is passed in rather than fetched via
    ``numba.get_num_threads()`` inside the kernel so the @njit-cache
    persists across runs (ctypes calls block caching with the
    "Cannot cache compiled function" NumbaWarning).
    """
    n = y_true.shape[0]
    chunk_size = (n + n_threads - 1) // n_threads
    local_sum_abs = np.zeros(n_threads, dtype=np.float64)
    local_sum_sqr = np.zeros(n_threads, dtype=np.float64)
    local_max_abs = np.zeros(n_threads, dtype=np.float64)
    local_sum_y = np.zeros(n_threads, dtype=np.float64)
    for tid in numba.prange(n_threads):
        start = tid * chunk_size
        end = min(start + chunk_size, n)
        s_abs = 0.0
        s_sqr = 0.0
        m = 0.0
        s_y = 0.0
        for i in range(start, end):
            err = y_true[i] - y_pred[i]
            abs_err = err if err >= 0.0 else -err
            s_abs += abs_err
            s_sqr += err * err
            if abs_err > m or abs_err != abs_err:  # propagate a NaN residual
                m = abs_err
            s_y += y_true[i]
        local_sum_abs[tid] = s_abs
        local_sum_sqr[tid] = s_sqr
        local_max_abs[tid] = m
        local_sum_y[tid] = s_y
    sum_abs = 0.0
    sum_sqr = 0.0
    max_abs = 0.0
    sum_y = 0.0
    for tid in range(n_threads):
        sum_abs += local_sum_abs[tid]
        sum_sqr += local_sum_sqr[tid]
        if local_max_abs[tid] > max_abs or local_max_abs[tid] != local_max_abs[tid]:  # propagate a NaN thread maximum
            max_abs = local_max_abs[tid]
        sum_y += local_sum_y[tid]
    return sum_abs, sum_sqr, max_abs, sum_y


@numba.njit(**NUMBA_NJIT_PARAMS)
def _fused_regression_welford_seq(y_true: np.ndarray, y_pred: np.ndarray):
    """Single-pass fused regression kernel (sequential).

    Returns ``(sum_abs_err, sum_sqr_err, max_abs_err, ss_tot)`` where
    ``ss_tot`` is the centred sum-of-squares of ``y_true`` computed via
    Welford's online algorithm in the SAME walk -- no separate second
    pass over ``y_true``. Welford is numerically stable (no large-mean
    cancellation), so this matches the prior two-pass centred SS to FP
    reduction-order (~1e-13), not the catastrophically-cancelling
    ``sum_y_sq - n*mean^2`` identity the module docstring warns against.
    """
    n = y_true.shape[0]
    sum_abs = 0.0
    sum_sqr = 0.0
    max_abs = 0.0
    mean = 0.0
    m2 = 0.0
    for i in range(n):
        err = y_true[i] - y_pred[i]
        abs_err = err if err >= 0.0 else -err
        sum_abs += abs_err
        sum_sqr += err * err
        if abs_err > max_abs or abs_err != abs_err:  # a NaN residual makes the maximum NaN, as it does for MAE/MSE
            max_abs = abs_err
        v = y_true[i]
        delta = v - mean
        mean += delta / (i + 1)
        m2 += delta * (v - mean)
    return sum_abs, sum_sqr, max_abs, m2


@numba.njit(**NUMBA_NJIT_PARAMS, parallel=True)
def _fused_regression_welford_par(y_true: np.ndarray, y_pred: np.ndarray, n_threads: int):
    """Single-pass fused regression kernel (parallel, per-thread Welford).

    Per-thread (count, mean, M2) accumulators are combined serially via
    Chan's parallel variance-combine formula, sidestepping both the
    second pass over ``y_true`` and the racy in-prange reduction. See
    ``_fused_regression_welford_seq`` for the numerical-stability note.
    """
    n = y_true.shape[0]
    chunk_size = (n + n_threads - 1) // n_threads
    local_sum_abs = np.zeros(n_threads, dtype=np.float64)
    local_sum_sqr = np.zeros(n_threads, dtype=np.float64)
    local_max_abs = np.zeros(n_threads, dtype=np.float64)
    local_count = np.zeros(n_threads, dtype=np.float64)
    local_mean = np.zeros(n_threads, dtype=np.float64)
    local_m2 = np.zeros(n_threads, dtype=np.float64)
    for tid in numba.prange(n_threads):
        start = tid * chunk_size
        end = min(start + chunk_size, n)
        s_abs = 0.0
        s_sqr = 0.0
        m = 0.0
        cnt = 0.0
        mean = 0.0
        m2 = 0.0
        for i in range(start, end):
            err = y_true[i] - y_pred[i]
            abs_err = err if err >= 0.0 else -err
            s_abs += abs_err
            s_sqr += err * err
            if abs_err > m or abs_err != abs_err:  # propagate a NaN residual
                m = abs_err
            v = y_true[i]
            cnt += 1.0
            delta = v - mean
            mean += delta / cnt
            m2 += delta * (v - mean)
        local_sum_abs[tid] = s_abs
        local_sum_sqr[tid] = s_sqr
        local_max_abs[tid] = m
        local_count[tid] = cnt
        local_mean[tid] = mean
        local_m2[tid] = m2
    sum_abs = 0.0
    sum_sqr = 0.0
    max_abs = 0.0
    tot_cnt = 0.0
    tot_mean = 0.0
    tot_m2 = 0.0
    for tid in range(n_threads):
        sum_abs += local_sum_abs[tid]
        sum_sqr += local_sum_sqr[tid]
        if local_max_abs[tid] > max_abs or local_max_abs[tid] != local_max_abs[tid]:  # propagate a NaN thread maximum
            max_abs = local_max_abs[tid]
        cb = local_count[tid]
        if cb > 0.0:
            if tot_cnt == 0.0:
                tot_cnt = cb
                tot_mean = local_mean[tid]
                tot_m2 = local_m2[tid]
            else:
                delta = local_mean[tid] - tot_mean
                combined = tot_cnt + cb
                tot_mean = tot_mean + delta * cb / combined
                tot_m2 = tot_m2 + local_m2[tid] + delta * delta * tot_cnt * cb / combined
                tot_cnt = combined
    return sum_abs, sum_sqr, max_abs, tot_m2


@numba.njit(**NUMBA_NJIT_PARAMS)
def _fused_regression_pass2_seq(y_true: np.ndarray, y_mean: float) -> float:
    """Pass 2: centred sum-of-squares around the pre-computed mean."""
    n = y_true.shape[0]
    ss = 0.0
    for i in range(n):
        d = y_true[i] - y_mean
        ss += d * d
    return ss


@numba.njit(**NUMBA_NJIT_PARAMS, parallel=True)
def _fused_regression_pass2_par(y_true: np.ndarray, y_mean: float) -> float:
    """Parallel (``prange``) pass 2, same computation as :func:`_fused_regression_pass2_seq`: centred sum-of-squares around the pre-computed mean."""
    n = y_true.shape[0]
    ss = 0.0
    for i in numba.prange(n):
        d = y_true[i] - y_mean
        ss += d * d
    return ss


def fast_regression_metrics_block(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute MAE / RMSE / MaxError / R^2 from a single fused pass.

    Returns a dict ``{"MAE": ..., "RMSE": ..., "MaxError": ..., "R2": ...}``.
    Drop-in replacement for the 4 separate ``fast_*`` calls used by the
    regression reporting block; 2.3-3.4x faster across the typical
    ``n in {10k, 500k, 5M}`` regime.

    1-D input only (the report-side call site always passes 1-D arrays
    via ``squeeze``). For 2-D / multioutput regression the caller should
    fall through to the per-output ``fast_*`` helpers; multioutput
    aggregation has a non-trivial dispatch and the speedup of fusing one
    target's pass doesn't compose cleanly across outputs.
    """
    _check_equal_length(y_true, y_pred)
    yt = np.ascontiguousarray(np.asarray(y_true), dtype=np.float64)
    yp = np.ascontiguousarray(np.asarray(y_pred), dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1:
        raise ValueError(
            "fast_regression_metrics_block expects 1-D arrays; got shapes "
            f"y_true={yt.shape}, y_pred={yp.shape}. For 2-D / multioutput "
            "regression call the individual fast_* helpers."
        )
    n = yt.shape[0]
    if n == 0:
        # NaN, not 0.0: zero error is the best possible MAE/RMSE/MaxError, so an empty split would win any min()
        # selection it entered. The per-metric fast_* helpers raise instead; this block feeds reporting, where one
        # empty split must show up as missing rather than abort the whole report.
        return {"MAE": np.nan, "RMSE": np.nan, "MaxError": np.nan, "R2": np.nan}
    use_par = n >= _PARALLEL_REDUCTION_THRESHOLD
    # bench-attempt-rejected (2026-06-14): folding pass2 into pass1 via Welford (_fused_regression_welford_*)
    # was slower e2e at N=10M -- separate-process A/B 25.8ms->29.2ms (min), 40.8ms->56.4ms (median). The 10M
    # serial-dependency `delta/cnt` divisions cost more than the second sequential 80MB read this two-pass
    # kernel does (memory bandwidth is cheap here). See _benchmarks/bench_fused_regression_welford.py. The
    # initial standalone bench reading 1.6-1.8x was a warm-order artifact; trust the separate-process number.
    if use_par:
        sum_abs, sum_sqr, max_abs, sum_y = _fused_regression_pass1_par(yt, yp, numba.get_num_threads())
        y_mean = sum_y / n
        ss_tot = _fused_regression_pass2_par(yt, y_mean)
    else:
        sum_abs, sum_sqr, max_abs, sum_y = _fused_regression_pass1_seq(yt, yp)
        y_mean = sum_y / n
        ss_tot = _fused_regression_pass2_seq(yt, y_mean)
    mae = sum_abs / n
    mse = sum_sqr / n
    rmse = float(np.sqrt(mse))
    if ss_tot <= 0.0:
        # sklearn convention (verified against sklearn.metrics.r2_score directly): constant y_true with a
        # PERFECT fit -> R^2 = 1.0; constant y_true with any nonzero residual -> R^2 = 0.0. NOT -inf.
        r2 = 1.0 if sum_sqr == 0.0 else 0.0
    else:
        r2 = 1.0 - sum_sqr / ss_tot
    return {"MAE": float(mae), "RMSE": rmse, "MaxError": float(max_abs), "R2": float(r2)}
