"""Unary y-only composite transforms + chain meta-transform.

The bivariate registry transforms each take ``(y, base) -> T`` where ``base`` is a dominant feature column (e.g. a lag feature). For heavy-tailed targets where the dominant feature has been already absorbed by a bivariate composite (e.g. ``y-linres-lag1``) the remaining residual T is still skewed / leptokurtic; a unary y-only transform on T (or on raw y) can compress the tails further.

Production motivator: composite-CB on ``y-linres-lag1`` reported ``excess_kurt=+2.40`` on the residual; the recommended inner loss is MAE, but a unary ``cbrt`` / ``yeo_johnson`` applied to the residual would compress tails further and let RMSE-trained inners produce stable predictions.

This module ships:

- 6 unary y-transforms as pure-numpy ``forward / inverse / fit / domain_check`` tuples, no base argument:

  - ``cbrt_y`` -- signed cube-root: ``T = sign(y) * |y|^(1/3)``. Inverse: ``y = T^3``. No fitted params. Defined for all real y. Compresses heavy tails without breaking sign.
  - ``log_y`` -- shifted log: ``T = log(y + offset)`` where offset is fitted so ``min(y_train) + offset > 0``. Inverse: ``y = exp(T) - offset``. Caller restricted to ``y > -offset``.
  - ``yeo_johnson_y`` -- Yeo-Johnson power transform: ``lambda`` fitted via MLE on train. Works on all real y (unlike Box-Cox). Inverse uses the closed-form Yeo-Johnson inverse.
  - ``signed_power_y`` and ``box_cox_y`` -- signed power and Box-Cox power transforms (see their definitions below).
  - ``quantile_normal_y`` -- empirical-CDF -> standard Normal: ``T = Phi^{-1}((i + 0.5) / n)`` (Smith plotting positions, ties averaged). Inverse interpolates the fitted CDF. Robust to any monotone distortion of y but loses absolute scale.

- A ``chain_bivariate_then_unary`` composer that:
  - applies a bivariate transform first (``T1 = bivariate.forward(y, base)``),
  - then applies a unary transform on T1 (``T2 = unary.forward(T1)``),
  - inverts by reverse order at predict.

These helpers are pure numpy; registry and ``CompositeTargetEstimator`` wiring lives with the callers of these helpers. Tests pin the round-trip math at the helper level.
"""

from __future__ import annotations

import logging

from ._domain_shared import y_domain_finite

from typing import Any, Callable, Dict, Tuple, cast

import numpy as np

logger = logging.getLogger("mlframe.training.composite_transforms")

try:
    import numba as _numba

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - numba is a hard dep but allow graceful skip
    _numba = None
    _HAS_NUMBA = False

# numba JIT'd YJ forward/inverse beats numpy fancy-indexing from n>=~10k
# upward (bench at tests/perf/bench_yj_forward.py). Below this threshold the
# numpy path's lower per-call overhead wins, and the JIT compile cost
# (one-shot, but still ~100ms) doesn't amortise over a single Brent step on
# tiny data.
_YJ_NUMBA_MIN_N: int = 10_000

# Yeo-Johnson inverse has a lambda-dependent asymptote: for lam<0 the nonneg branch base ``t*lam+1`` reaches 0 at t=-1/lam (y->+inf) and goes negative beyond it; for lam>2 the neg branch base does the same. ``base**(1/lam)`` on a non-positive base is NaN, which ``np.clip`` cannot repair, so an out-of-range inner T-prediction silently poisoned predict()/predict_pre_clip. We floor the base to a tiny positive value so the inverse SATURATES at the asymptote (large finite y, then bounded by the post-inverse y-clip) instead of returning NaN. Floor only bites within ~1e-12 of the asymptote, so the forward/inverse round-trip stays value-identical on every realistic y.
_YJ_INV_BASE_FLOOR: float = 1e-12


if _HAS_NUMBA:

    # No ``nnan``/``ninf`` in fastmath: the forward path receives NaN rows, which must stay NaN as in the numpy twin.
    @_numba.njit(cache=True, fastmath={"nsz", "arcp", "contract"}, parallel=True)
    def _yj_forward_numba_kernel(y, lam):
        """Parallel numba kernel computing the Yeo-Johnson forward transform elementwise (branching on sign(y) and the lambda~0 / lambda~2 special cases), used by ``_yj_forward`` for n >= ``_YJ_NUMBA_MIN_N``."""
        n = y.shape[0]
        out = np.empty(n, dtype=np.float64)
        lam_is_zero = abs(lam) < 1e-12
        lam_is_two = abs(lam - 2.0) < 1e-12
        inv_lam = 0.0 if lam_is_zero else 1.0 / lam
        two_minus_lam = 2.0 - lam
        inv_2ml = 0.0 if lam_is_two else 1.0 / two_minus_lam
        for i in _numba.prange(n):
            yi = y[i]
            if yi >= 0.0:
                if lam_is_zero:
                    out[i] = np.log1p(yi)
                else:
                    out[i] = ((yi + 1.0) ** lam - 1.0) * inv_lam
            else:
                if lam_is_two:
                    out[i] = -np.log1p(-yi)
                else:
                    out[i] = -((-yi + 1.0) ** two_minus_lam - 1.0) * inv_2ml
        return out

    # fastmath=False on the inverse kernel: predict-time correctness needs
    # bit-exact match vs the numpy reference (the Brent fit hotspot is on
    # the forward path only, so dropping fastmath here costs nothing the
    # 5-10x speedup target cares about).
    @_numba.njit(cache=True, fastmath=False, parallel=True)
    def _yj_inverse_numba_kernel(t, lam):
        """Parallel numba kernel computing the closed-form Yeo-Johnson inverse elementwise, flooring the intermediate power base at ``_YJ_INV_BASE_FLOOR`` so out-of-range ``t`` saturates instead of producing NaN. Used by ``_yj_inverse`` for n >= ``_YJ_NUMBA_MIN_N``; runs with ``fastmath=False`` for bit-exact match against the numpy reference."""
        n = t.shape[0]
        out = np.empty(n, dtype=np.float64)
        lam_is_zero = abs(lam) < 1e-12
        lam_is_two = abs(lam - 2.0) < 1e-12
        inv_lam = 0.0 if lam_is_zero else 1.0 / lam
        two_minus_lam = 2.0 - lam
        inv_2ml = 0.0 if lam_is_two else 1.0 / two_minus_lam
        for i in _numba.prange(n):
            ti = t[i]
            if ti >= 0.0:
                if lam_is_zero:
                    out[i] = np.expm1(ti)
                else:
                    base = ti * lam + 1.0
                    if base < _YJ_INV_BASE_FLOOR:
                        base = _YJ_INV_BASE_FLOOR
                    out[i] = base**inv_lam - 1.0
            else:
                if lam_is_two:
                    out[i] = -np.expm1(-ti)
                else:
                    base = -ti * two_minus_lam + 1.0
                    if base < _YJ_INV_BASE_FLOOR:
                        base = _YJ_INV_BASE_FLOOR
                    out[i] = -(base**inv_2ml - 1.0)
        return out


# ----------------------------------------------------------------------
# cbrt_y -- signed cube-root, all real y, no fitted params.
# ----------------------------------------------------------------------


def cbrt_y_fit(y: np.ndarray) -> Dict[str, Any]:
    """Fit the signed cube-root transform: no learned parameters (returns an empty dict)."""
    return {}


def cbrt_y_forward(y: np.ndarray, params: Dict[str, Any] | None = None) -> np.ndarray:
    """Signed cube-root ``sign(y) * |y|**(1/3)`` (tail compression that preserves sign)."""
    return np.cbrt(np.asarray(y, dtype=np.float64))


def cbrt_y_inverse(t: np.ndarray, params: Dict[str, Any] | None = None) -> np.ndarray:
    """Inverse of the signed cube-root: ``t ** 3``."""
    arr = np.asarray(t, dtype=np.float64)
    return arr * arr * arr


def cbrt_y_domain(y: np.ndarray) -> np.ndarray:
    """Domain mask for the signed cube-root: valid wherever ``y`` is finite (defined on all real y)."""
    return y_domain_finite(y)


# ----------------------------------------------------------------------
# signed_power_y -- Tweedie-style signed power: T = sign(y) * |y|^p with p
# fitted to minimise |skew(T)| on train (a small 1-D grid search). Inverse
# y = sign(T) * |T|^(1/p). Generalises ``cbrt_y`` (fixed p=1/3): the fitted
# exponent adapts the tail-compression strength to the actual skew of the
# target, so a strongly right-skewed y (e.g. lognormal duration / cost) maps
# to a near-symmetric T that an RMSE-trained downstream model fits cleanly.
# ----------------------------------------------------------------------

_SIGNED_POWER_GRID: np.ndarray = np.linspace(0.1, 0.9, 17)
"""Candidate exponents for the fit-time skew-minimising 1-D search. Bounded to (0, 1): p<1 compresses heavy tails; p=1 is identity; p above 1 would expand tails (never the skew-reducing choice for a heavy-tailed y). The 0.1 floor keeps the inverse exponent 1/p finite and bounded (<=10)."""

_SIGNED_POWER_FIT_SUBSAMPLE: int = 100_000
"""Cap the rows used to estimate skew per grid point. Skew is a distributional statistic; 100k draws pin it to far below the grid step's effect, and the cap bounds the 17 ``|y|^p`` pows (the fit hotspot) at ~70ms regardless of n -- vs ~950ms on a full 1M-row scan. Forward/inverse still run on the full array; only the exponent search subsamples."""


def signed_power_y_fit(y: np.ndarray) -> Dict[str, Any]:
    """Fit the power ``p`` by minimising the absolute skew of ``T = sign(y) * |y|^p`` over ``_SIGNED_POWER_GRID``.

    The grid search is robust and cheap (17 forward evals on the finite train slice) and avoids the local-minima / boundary-gradient pitfalls a continuous optimiser hits on the |skew| objective. Falls back to ``p=1.0`` (identity) when fewer than 3 finite rows are available to estimate skew. On large train sets the skew estimate is taken on a stride-subsample of ``_SIGNED_POWER_FIT_SUBSAMPLE`` rows (skew converges long before that; bounds the per-fit pow cost).
    """
    arr = np.asarray(y, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size < 3:
        return {"p": 1.0}
    if finite.size > _SIGNED_POWER_FIT_SUBSAMPLE:
        stride = finite.size // _SIGNED_POWER_FIT_SUBSAMPLE
        finite = finite[::stride]
    sign = np.sign(finite)
    absval = np.abs(finite)

    def _abs_skew(p: float) -> float:
        """|skew| of ``sign(y) * |y|^p`` on the fit sample (inf when T is constant)."""
        t = sign * absval**p
        std = float(t.std())
        if std <= 0.0:
            return float("inf")
        m = float(t.mean())
        return abs(float((((t - m) / std) ** 3).mean()))

    best_p = 1.0
    best_skew = np.inf
    for p in _SIGNED_POWER_GRID:
        skew = _abs_skew(float(p))
        if skew < best_skew:
            best_skew = skew
            best_p = float(p)
    # Identity (p = 1) is kept unless the best grid exponent reduces |skew| by more than twice the skew's sampling SE (sqrt(6/n)). An odd power
    # keeps a symmetric target symmetric, so on such a target every p has |skew| ~ 0 and the grid minimum was pure noise: the fit always picked
    # some p <= 0.9, an unneeded warp whose inverse |T|^(1/p) only amplifies T_hat error.
    identity_skew = _abs_skew(1.0)
    if not best_skew < identity_skew - 2.0 * float(np.sqrt(6.0 / finite.size)):
        best_p = 1.0
    return {"p": best_p}


def signed_power_y_forward(y: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Signed power transform ``sign(y) * |y|**p`` using the fitted exponent ``params["p"]``."""
    p = float(params["p"])
    arr = np.asarray(y, dtype=np.float64)
    return cast("np.ndarray", np.sign(arr) * np.abs(arr) ** p)


def signed_power_y_inverse(t: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Inverse of the signed power transform: ``sign(t) * |t|**(1/p)``."""
    p = float(params["p"])
    arr = np.asarray(t, dtype=np.float64)
    return cast("np.ndarray", np.sign(arr) * np.abs(arr) ** (1.0 / p))


def signed_power_y_domain(y: np.ndarray, params: Dict[str, Any] | None = None) -> np.ndarray:
    """Domain mask for the signed power transform: valid wherever ``y`` is finite."""
    return y_domain_finite(y)


# ----------------------------------------------------------------------
# log_y -- shifted log; ``offset`` fitted so min(y_train) + offset > 0.
# ----------------------------------------------------------------------

_LOG_OFFSET_SAFETY: float = 1.0
"""Margin above |min(y_train)| for a constant non-positive target, whose spread cannot set the scale."""

_LOG_OFFSET_REL: float = 0.1
"""Margin above |min(y_train)| for a non-positive target, as a fraction of its standard deviation."""


def log_y_fit(y: np.ndarray) -> Dict[str, Any]:
    """Fit the shifted-log offset so ``min(y_train) + offset > 0``.

    A strictly positive target takes the plain log (offset 0). The offset used to add 1.0 in raw y units even then, so on
    a target of order 1e-3 ``log(y + 1)`` was nearly the identity (no compression at all) while on 1e6 it was a log: the
    transform's shape depended on the target's units. A non-positive target is lifted by a margin relative to its own
    spread, so the shape is the same at every scale.
    """
    arr = np.asarray(y, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"offset": _LOG_OFFSET_SAFETY}
    y_min = float(finite.min())
    if y_min > 0.0:
        return {"offset": 0.0}
    spread = float(np.std(finite))
    return {"offset": -y_min + (_LOG_OFFSET_REL * spread if spread > 0.0 else _LOG_OFFSET_SAFETY)}


def log_y_forward(y: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Shifted log ``log(y + offset)`` using the fitted ``params["offset"]``."""
    offset = float(params["offset"])
    # offset normally lifts y into the positive domain; a stray non-positive row yields NaN (handled by the
    # downstream domain/clip guards) -- silence the expected invalid-log RuntimeWarning rather than spam it.
    with np.errstate(invalid="ignore", divide="ignore"):
        return cast("np.ndarray", np.log(np.asarray(y, dtype=np.float64) + offset))


def log_y_inverse(t: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Inverse of the shifted log: ``exp(t) - offset``."""
    offset = float(params["offset"])
    return np.exp(np.asarray(t, dtype=np.float64)) - offset


def log_y_domain(y: np.ndarray, params: Dict[str, Any] | None = None) -> np.ndarray:
    """Domain mask for the shifted log: valid where ``y`` is finite and ``y + offset > 0``."""
    arr = np.asarray(y, dtype=np.float64)
    if params is None:
        return np.isfinite(arr)
    offset = float(params["offset"])
    return np.isfinite(arr) & (arr + offset > 0.0)


# ----------------------------------------------------------------------
# yeo_johnson_y -- Yeo-Johnson power transform with fitted lambda.
# ----------------------------------------------------------------------
# The Yeo-Johnson transform is a smooth generalisation of Box-Cox that supports negative y. The closed-form definition is:
#   y >= 0, lambda != 0: ((y + 1)^lambda - 1) / lambda
#   y >= 0, lambda == 0: log(y + 1)
#   y <  0, lambda != 2: -(((-y + 1)^(2 - lambda) - 1) / (2 - lambda))
#   y <  0, lambda == 2: -log(-y + 1)
# Inverse mirrors with branch on sign(t) and matching lambda branch.


def _yj_forward_scalar(y: float, lam: float) -> float:
    """Scalar (non-vectorised) reference implementation of the Yeo-Johnson forward transform, kept as the reference that ``_yj_forward`` is checked against (parity pinned in tests/training/composite/transforms/test_yj_forward_scalar_parity.py); the objective is evaluated at a single ``lam``."""
    if y >= 0.0:
        if abs(lam) < 1e-12:
            return float(np.log1p(y))
        return float((np.power(y + 1.0, lam) - 1.0) / lam)
    if abs(lam - 2.0) < 1e-12:
        return float(-np.log1p(-y))
    return float(-(np.power(-y + 1.0, 2.0 - lam) - 1.0) / (2.0 - lam))


def _yj_inverse_scalar(t: float, lam: float) -> float:
    """Scalar (non-vectorised) reference implementation of the closed-form Yeo-Johnson inverse, base-floored at ``_YJ_INV_BASE_FLOOR`` to avoid NaN near the lambda-dependent asymptote."""
    if t >= 0.0:
        if abs(lam) < 1e-12:
            return float(np.expm1(t))
        base = max(t * lam + 1.0, _YJ_INV_BASE_FLOOR)
        return float(np.power(base, 1.0 / lam) - 1.0)
    if abs(lam - 2.0) < 1e-12:
        return float(-np.expm1(-t))
    base = max(-t * (2.0 - lam) + 1.0, _YJ_INV_BASE_FLOOR)
    return float(-(np.power(base, 1.0 / (2.0 - lam)) - 1.0))


def _fitted_t_range(t: np.ndarray) -> Dict[str, float]:
    """Train-time range of the forward-transformed target, stored so the inverse can clamp an inner prediction to it.

    For lambda < 0 the power inverse has an asymptote at ``t = -1/lambda``; an inner model predicting past it hit the
    base floor and saturated at ``floor**(1/lambda)`` (1e6 at lambda=-2), so one such row out of ~15k val rows made a
    y-scale RMSE of ~8167 on two unrelated targets. Clamping to the train T range keeps the inverse inside the y range
    the transform was fitted on, which is where it is invertible without saturation.
    """
    finite_t = t[np.isfinite(t)]
    if finite_t.size == 0:
        return {}
    return {"t_lo": float(finite_t.min()), "t_hi": float(finite_t.max())}


def _clamp_to_fitted_t_range(arr: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Clamp inner T predictions to the train T range recorded by ``_fitted_t_range``; params fitted before the range was recorded pass through unchanged."""
    lo = params.get("t_lo")
    hi = params.get("t_hi")
    if lo is None or hi is None:
        return arr
    # np.asarray, not a bare np.clip: numpy 2.4's stub types clip's return as Any, so the declared
    # ndarray return tripped no-any-return in CI while the local env's numpy 2.3 typed it fine.
    return np.asarray(np.clip(arr, lo, hi))


def _yj_forward_numpy(y: np.ndarray, lam: float) -> np.ndarray:
    """Vectorised numpy reference implementation of the Yeo-Johnson forward transform (fancy-indexed split on sign(y)); used by ``_yj_forward`` below the numba size threshold or when numba is unavailable."""
    out = np.empty_like(y, dtype=np.float64)
    nonneg = y >= 0.0
    pos = y[nonneg]
    neg = y[~nonneg]
    if abs(lam) < 1e-12:
        out[nonneg] = np.log1p(pos)
    else:
        out[nonneg] = (np.power(pos + 1.0, lam) - 1.0) / lam
    if abs(lam - 2.0) < 1e-12:
        out[~nonneg] = -np.log1p(-neg)
    else:
        out[~nonneg] = -(np.power(-neg + 1.0, 2.0 - lam) - 1.0) / (2.0 - lam)
    return out


def _yj_inverse_numpy(t: np.ndarray, lam: float) -> np.ndarray:
    """Vectorised numpy reference implementation of the closed-form Yeo-Johnson inverse (fancy-indexed split on sign(t), base-floored via ``np.maximum`` to avoid NaN near the asymptote); used by ``_yj_inverse`` below the numba size threshold or when numba is unavailable."""
    out = np.empty_like(t, dtype=np.float64)
    nonneg = t >= 0.0
    pos = t[nonneg]
    neg = t[~nonneg]
    if abs(lam) < 1e-12:
        out[nonneg] = np.expm1(pos)
    else:
        base_pos = np.maximum(pos * lam + 1.0, _YJ_INV_BASE_FLOOR)
        out[nonneg] = np.power(base_pos, 1.0 / lam) - 1.0
    if abs(lam - 2.0) < 1e-12:
        out[~nonneg] = -np.expm1(-neg)
    else:
        base_neg = np.maximum(-neg * (2.0 - lam) + 1.0, _YJ_INV_BASE_FLOOR)
        out[~nonneg] = -(np.power(base_neg, 1.0 / (2.0 - lam)) - 1.0)
    return out


def _yj_forward(y: np.ndarray, lam: float) -> np.ndarray:
    """Yeo-Johnson forward transform. Size-dispatches to a numba parallel
    kernel when ``n >= _YJ_NUMBA_MIN_N`` (5-10x speedup at n>=50k, bench
    at tests/perf/bench_yj_forward.py). Falls back to the numpy reference
    on tiny inputs or when numba is unavailable; the numba path matches
    the numpy reference within ~1e-13 (fastmath=True)."""
    if _HAS_NUMBA and y.shape[0] >= _YJ_NUMBA_MIN_N:
        return np.asarray(_yj_forward_numba_kernel(y, lam))
    return _yj_forward_numpy(y, lam)


def _yj_inverse(t: np.ndarray, lam: float) -> np.ndarray:
    """Yeo-Johnson inverse transform. See ``_yj_forward`` for the
    dispatch contract; same numba/numpy size-dispatch."""
    if _HAS_NUMBA and t.shape[0] >= _YJ_NUMBA_MIN_N:
        return np.asarray(_yj_inverse_numba_kernel(t, lam))
    return _yj_inverse_numpy(t, lam)


def yeo_johnson_y_fit(y: np.ndarray) -> Dict[str, Any]:
    """Fit lambda via Brent minimisation of negative log-likelihood (MLE) on a normality-fit objective. Falls back to lambda=1.0 (identity-ish) on numerical failure.

    Implementation note: scipy.stats.yeojohnson_normmax / sklearn PowerTransformer would both work but pull heavy deps; the closed-form likelihood here keeps the file self-contained for the unit tests. The objective is the standard YJ profile log-likelihood (constant variance + Jacobian correction). Range for lambda is clipped to [-2, 4] which covers all practical heavy-tail compression / expansion needs.
    """
    arr = np.asarray(y, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size < 4:
        return {"lambda": 1.0}
    n = float(finite.size)

    def neg_loglik(lam: float) -> float:
        """YJ profile negative log-likelihood at ``lam`` (variance term minus the log-Jacobian correction); the objective minimised by Brent search to fit lambda."""
        t = _yj_forward(finite, lam)
        var = float(t.var())
        if var <= 0.0:
            return float("inf")
        # YJ log-Jacobian: sum sign(y) * (lambda - 1) * log(|y| + 1)... but we use the equivalent form: profile likelihood with Jacobian correction subsumed into the variance term and a (lambda - 1) sum log term.
        log_jac = float(np.sum(np.sign(finite) * (lam - 1.0) * np.log(np.abs(finite) + 1.0)))
        return float(0.5 * n * np.log(var) - log_jac)

    try:
        from scipy.optimize import minimize_scalar

        result = minimize_scalar(neg_loglik, bounds=(-2.0, 4.0), method="bounded", options={"xatol": 1e-4})
        lam = float(result.x) if result.success else 1.0
    except Exception as e:
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(
            logger,
            "yeo_johnson_lambda_mle_failed",
            logging.WARNING,
            "Yeo-Johnson lambda MLE optimization failed (%s: %s); defaulting to lambda=1.0 (near-identity transform).",
            type(e).__name__,
            e,
        )
        lam = 1.0
    lam = float(np.clip(lam, -2.0, 4.0))
    return {"lambda": lam, **_fitted_t_range(_yj_forward(finite, lam))}


def yeo_johnson_y_forward(y: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Yeo-Johnson forward transform using the fitted ``params["lambda"]`` (defined on all real y)."""
    return _yj_forward(np.asarray(y, dtype=np.float64), float(params["lambda"]))


def yeo_johnson_y_inverse(t: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Closed-form inverse of the Yeo-Johnson transform for the fitted ``params["lambda"]``."""
    arr = _clamp_to_fitted_t_range(np.asarray(t, dtype=np.float64), params)
    return _yj_inverse(arr, float(params["lambda"]))


def yeo_johnson_y_domain(y: np.ndarray, params: Dict[str, Any] | None = None) -> np.ndarray:
    """Domain mask for Yeo-Johnson: valid wherever ``y`` is finite."""
    return y_domain_finite(y)


# ----------------------------------------------------------------------
# box_cox_y -- Box-Cox power transform with lambda fitted by MLE.
# Sibling of yeo_johnson_y for STRICTLY-POSITIVE targets: on y > 0 the
# Box-Cox MLE is the classical, slightly tighter fit (no negative-branch
# compromise in the likelihood). Mixed-sign targets must use yeo_johnson_y.
# ----------------------------------------------------------------------

_BOX_COX_LAMBDA_RANGE: tuple[float, float] = (-2.0, 4.0)
"""Fitted lambda is clipped to this range, matching the yeo_johnson_y convention: it covers all practical tail compression / expansion needs while keeping the inverse power ``(t*lam+1)**(1/lam)`` numerically tame."""

_BC_INV_BASE_FLOOR: float = 1e-12
"""Same asymptote guard as ``_YJ_INV_BASE_FLOOR``: for lam != 0 the inverse base ``t*lam + 1`` can go non-positive on an out-of-range inner T-prediction; flooring it saturates the inverse at a large finite y instead of emitting NaN."""


def box_cox_y_fit(y: np.ndarray) -> Dict[str, Any]:
    """Fit lambda by MLE via ``scipy.stats.boxcox`` on the finite strictly-positive train rows, in the normalised form.

    ``y`` is divided by its geometric mean ``y_scale`` before the power: the MLE lambda is unchanged by that rescaling, but
    on a target far from 1 (y ~ 5.7e8 with a spread of 5e5) a bounded lambda of -2 made ``(y**lam - 1) / lam`` equal 0.5
    for every row in float64, so the inverse could not recover y at all. Falls back to lambda=1.0 (identity-ish) when
    fewer than 4 usable rows, constant y, or numerical failure.
    """
    arr = np.asarray(y, dtype=np.float64)
    pos = arr[np.isfinite(arr) & (arr > 0.0)]
    if pos.size < 4 or float(pos.min()) == float(pos.max()):
        return {"lambda": 1.0}
    y_scale = float(np.exp(np.mean(np.log(pos))))
    pos = pos / y_scale
    try:
        from scipy.stats import boxcox

        _, lam = boxcox(pos)
        lam = float(lam)
        if not np.isfinite(lam):
            lam = 1.0
    except Exception as e:
        logger.warning("Box-Cox lambda computation failed, defaulting to 1.0: %s", e)
        lam = 1.0
    lam = float(np.clip(lam, *_BOX_COX_LAMBDA_RANGE))
    return {"lambda": lam, "y_scale": y_scale, **_fitted_t_range(box_cox_y_forward(pos, {"lambda": lam}))}


def box_cox_y_forward(y: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Box-Cox forward: ``(y**lam - 1) / lam`` (``log(y)`` at lam=0) using the fitted ``params["lambda"]``. Defined for y > 0 only (domain-gated upstream)."""
    from scipy.special import boxcox as _bc

    arr = np.asarray(y, dtype=np.float64) / float(params.get("y_scale", 1.0))  # params fitted before the scale existed use 1.0
    # A stray non-positive row (predict-time domain fallback handles it) yields NaN; silence the expected warning.
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(_bc(arr, float(params["lambda"])), dtype=np.float64)


def box_cox_y_inverse(t: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Closed-form Box-Cox inverse ``(t*lam + 1)**(1/lam)`` (``exp(t)`` at lam=0), flooring the power base at ``_BC_INV_BASE_FLOOR`` so out-of-range t saturates instead of producing NaN."""
    lam = float(params["lambda"])
    arr = _clamp_to_fitted_t_range(np.asarray(t, dtype=np.float64), params)
    y_scale = float(params.get("y_scale", 1.0))
    if abs(lam) < 1e-12:
        return cast(np.ndarray, y_scale * np.exp(arr))
    base = np.maximum(arr * lam + 1.0, _BC_INV_BASE_FLOOR)
    return np.asarray(y_scale * np.power(base, 1.0 / lam))


def box_cox_y_domain(y: np.ndarray, params: Dict[str, Any] | None = None) -> np.ndarray:
    """Domain mask for Box-Cox: finite AND strictly positive y."""
    arr = np.asarray(y, dtype=np.float64)
    return np.asarray(np.isfinite(arr) & (arr > 0.0))


# ----------------------------------------------------------------------
# quantile_normal_y -- empirical-CDF mapping y -> standard Normal.
# ----------------------------------------------------------------------


def quantile_normal_y_fit(y: np.ndarray, n_quantiles: int = 1000) -> Dict[str, Any]:
    """Fit empirical CDF as a knot table. At predict-time the wrapper interpolates the y -> uniform map then applies the standard-Normal quantile function.

    ``n_quantiles`` controls the knot density; 1000 captures the empirical distribution to <0.1% percentile error on practical N.
    """
    arr = np.asarray(y, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size < 2:
        return {"knots_y": np.array([0.0, 1.0]), "knots_q": np.array([0.0, 1.0])}
    sorted_y = np.sort(finite)
    n = sorted_y.size
    # Equi-spaced ranks 1..n_quantiles taken from the sorted sample.
    n_knots = int(min(n_quantiles, n))
    idx = np.linspace(0, n - 1, n_knots).astype(np.int64)
    # One knot per distinct value, at the mid-rank of its tie block. Duplicate knots made np.interp map every tied y to the plotting position of the LAST
    # duplicate (a mass point of 90% zeros read as the 0.90 quantile instead of 0.45).
    knots_y = np.unique(sorted_y[idx])
    first = np.searchsorted(sorted_y, knots_y, side="left")
    last = np.searchsorted(sorted_y, knots_y, side="right") - 1
    # Smith's plotting position (i + 0.5) / n, averaged over the tie block (i from ``first`` to ``last``); matches sklearn QuantileTransformer convention.
    knots_q = (first + last + 1) / (2.0 * n)
    return {"knots_y": knots_y, "knots_q": knots_q}


def _qn_clip_eps(knots_q: np.ndarray) -> float:
    """Clip bound for the ECDF value: the smaller tail mass beyond the extreme knots, so every knot stays inside ``[eps, 1-eps]`` (exactly invertible)
    while ``ndtri`` stays finite. Degenerate knot tables (the 2-point ``[0, 1]`` fallback) keep the legacy ``1/(2*n)``."""
    if knots_q.size == 0:
        return 0.25
    eps = float(min(knots_q[0], 1.0 - knots_q[-1]))
    if not (0.0 < eps < 0.5):
        eps = 1.0 / (2.0 * max(knots_q.size, 2))
    return eps


def quantile_normal_y_forward(y: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Map ``y`` to a standard Normal via the fitted empirical CDF knots then the Normal quantile function."""
    from scipy.special import ndtri

    knots_y = np.asarray(params["knots_y"], dtype=np.float64)
    knots_q = np.asarray(params["knots_q"], dtype=np.float64)
    arr = np.asarray(y, dtype=np.float64)
    # Map y -> uniform via interp; clip to (eps, 1-eps) so the Normal quantile stays finite at the tails.
    q = np.interp(arr, knots_y, knots_q)
    # Clip at the extreme stored plotting positions, not at 1/(2*n_knots): with n > n_knots the knot-count eps sat inside the knot range and
    # collapsed the bottom/top train rows onto one T value, a lossy round trip on exactly the tail rows this transform exists for.
    eps = _qn_clip_eps(knots_q)
    q = np.clip(q, eps, 1.0 - eps)
    # ndtri is the bare standard-normal inverse-CDF kernel underlying norm.ppf -- bit-identical, ~2.4x faster (no rv_continuous wrapper).
    return np.asarray(ndtri(q))


def quantile_normal_y_inverse(t: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """Inverse of the quantile-normal map: Normal CDF then interpolate back through the fitted CDF knots to y."""
    from scipy.special import ndtr

    knots_y = np.asarray(params["knots_y"], dtype=np.float64)
    knots_q = np.asarray(params["knots_q"], dtype=np.float64)
    # ndtr is the bare standard-normal CDF kernel underlying norm.cdf -- bit-identical, ~2.4x faster (no rv_continuous wrapper).
    q = ndtr(np.asarray(t, dtype=np.float64))
    # Inverse interp: knots_q -> knots_y.
    return np.asarray(np.interp(q, knots_q, knots_y))


def quantile_normal_y_domain(y: np.ndarray, params: Dict[str, Any] | None = None) -> np.ndarray:
    """Domain mask for the quantile-normal map: valid wherever ``y`` is finite."""
    return y_domain_finite(y)


# ----------------------------------------------------------------------
# chain_bivariate_then_unary -- compose a (y, base) -> T1 bivariate with a T1 -> T2 unary.
# ----------------------------------------------------------------------
# Take a SURVIVING bivariate composite spec (e.g. ``linear_residual`` on a lag base) and stack one of the unary transforms above on top. The model learns the doubly-transformed target; at predict time the inverse runs unary first, then bivariate.

UnaryFns = Tuple[
    Callable[[np.ndarray], Dict[str, Any]],
    Callable[[np.ndarray, Dict[str, Any]], np.ndarray],
    Callable[[np.ndarray, Dict[str, Any]], np.ndarray],
]
"""(fit, forward, inverse) for the unary half of a chain."""


def chain_bivariate_then_unary_fit(
    y: np.ndarray,
    base: np.ndarray,
    bivariate_fit: Callable[[np.ndarray, np.ndarray], Dict[str, Any]],
    bivariate_forward: Callable[[np.ndarray, np.ndarray, Dict[str, Any]], np.ndarray],
    unary: UnaryFns,
    sample_weight: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Fit the bivariate on (y, base), apply forward to get T1, then fit the unary on T1.

    ``sample_weight`` reaches the bivariate fit when it accepts one (the chain used to drop it, so a weighted ``linear_residual`` and its own
    chains were fitted differently); the unary stage, whose fits take no weights, is fitted on the rows with positive weight.
    """
    bi_params, keep = _chain_fit_bivariate(bivariate_fit, y, base, sample_weight)
    t1 = bivariate_forward(y, base, bi_params)
    unary_fit_fn = unary[0]
    un_params = unary_fit_fn(t1 if keep is None else np.asarray(t1)[keep])
    return {"bivariate_params": bi_params, "unary_params": un_params}


def _chain_fit_bivariate(
    bivariate_fit: Callable[..., Dict[str, Any]],
    y: np.ndarray,
    base: np.ndarray,
    sample_weight: np.ndarray | None,
) -> tuple[Dict[str, Any], np.ndarray | None]:
    """Fit a chain's bivariate half, forwarding ``sample_weight`` when its fit declares it; also return the positive-weight row mask the unary
    stages fit on (``None`` when unweighted). A bivariate that takes no weights is fitted unweighted, with a throttled warning."""
    if sample_weight is None:
        return bivariate_fit(y, base), None
    from ._call_gateway import callable_accepts

    w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    keep = np.isfinite(w) & (w > 0)
    if callable_accepts(bivariate_fit, "sample_weight"):
        return bivariate_fit(y, base, sample_weight=w), keep
    from mlframe.utils.log_throttle import log_throttle

    log_throttle(
        logger,
        "chain_bivariate_ignores_sample_weight",
        logging.WARNING,
        "chain transform: bivariate fit %s takes no sample_weight; its half of the chain is fitted unweighted.",
        getattr(bivariate_fit, "__name__", bivariate_fit),
    )
    return bivariate_fit(y, base), keep


def chain_bivariate_then_unary_forward(
    y: np.ndarray,
    base: np.ndarray,
    params: Dict[str, Any],
    bivariate_forward: Callable[[np.ndarray, np.ndarray, Dict[str, Any]], np.ndarray],
    unary: UnaryFns,
) -> np.ndarray:
    """Forward a bivariate-then-unary chain: bivariate ``(y, base) -> T1`` then unary ``T1 -> T2``."""
    t1 = bivariate_forward(y, base, params["bivariate_params"])
    return unary[1](t1, params["unary_params"])


def chain_bivariate_then_unary_inverse(
    t2: np.ndarray,
    base: np.ndarray,
    params: Dict[str, Any],
    bivariate_inverse: Callable[[np.ndarray, np.ndarray, Dict[str, Any]], np.ndarray],
    unary: UnaryFns,
) -> np.ndarray:
    """Invert a bivariate-then-unary chain in reverse order: unary inverse then bivariate inverse."""
    t1_hat = unary[2](t2, params["unary_params"])
    return bivariate_inverse(t1_hat, base, params["bivariate_params"])


# ----------------------------------------------------------------------
# Multi-stage chains: bivariate + 2+ unary stages. E.g.
# chain([linres, cbrt, quantile_normal]) for very heavy-tail residuals
# where a single unary does not bring the distribution close to Gaussian.
# The composer applies stages in order at forward time and in reverse order
# at inverse time.
# ----------------------------------------------------------------------


def chain_multi_stage_fit(
    y: np.ndarray,
    base: np.ndarray,
    *,
    bivariate_fit: Callable[[np.ndarray, np.ndarray], Dict[str, Any]],
    bivariate_forward: Callable[[np.ndarray, np.ndarray, Dict[str, Any]], np.ndarray],
    unary_stages: list[UnaryFns],
    sample_weight: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Fit a bivariate composite + N unary stages sequentially.

    Returns ``{"bivariate_params": ..., "unary_stage_params": [params_1, params_2, ...]}``.
    Each unary's ``fit`` runs on the OUTPUT of the previous stage so the per-stage params reflect the actual distribution that stage sees.
    ``sample_weight`` is honoured as in :func:`chain_bivariate_then_unary_fit`.
    """
    bi_params, keep = _chain_fit_bivariate(bivariate_fit, y, base, sample_weight)
    t = bivariate_forward(y, base, bi_params)
    stage_params: list[Dict[str, Any]] = []
    for fit_fn, forward_fn, _inv_fn in unary_stages:
        p = fit_fn(t if keep is None else np.asarray(t)[keep])
        stage_params.append(p)
        t = forward_fn(t, p)
    return {"bivariate_params": bi_params, "unary_stage_params": stage_params}


def chain_multi_stage_forward(
    y: np.ndarray,
    base: np.ndarray,
    params: Dict[str, Any],
    *,
    bivariate_forward: Callable[[np.ndarray, np.ndarray, Dict[str, Any]], np.ndarray],
    unary_stages: list[UnaryFns],
) -> np.ndarray:
    """Forward a multi-stage chain: bivariate then each unary stage in order."""
    t = bivariate_forward(y, base, params["bivariate_params"])
    for (_fit, forward_fn, _inv), p in zip(unary_stages, params["unary_stage_params"]):
        t = forward_fn(t, p)
    return t


def chain_multi_stage_inverse(
    t_final: np.ndarray,
    base: np.ndarray,
    params: Dict[str, Any],
    *,
    bivariate_inverse: Callable[[np.ndarray, np.ndarray, Dict[str, Any]], np.ndarray],
    unary_stages: list[UnaryFns],
) -> np.ndarray:
    """Invert a multi-stage chain: unary stages in reverse order then the bivariate inverse."""
    t = t_final
    # Unary stages: reverse order at inverse time.
    for (_fit, _forward, inv_fn), p in zip(
        reversed(unary_stages),
        reversed(params["unary_stage_params"]),
    ):
        t = inv_fn(t, p)
    return bivariate_inverse(t, base, params["bivariate_params"])


__all__ = [
    "cbrt_y_fit",
    "cbrt_y_forward",
    "cbrt_y_inverse",
    "cbrt_y_domain",
    "signed_power_y_fit",
    "signed_power_y_forward",
    "signed_power_y_inverse",
    "signed_power_y_domain",
    "log_y_fit",
    "log_y_forward",
    "log_y_inverse",
    "log_y_domain",
    "yeo_johnson_y_fit",
    "yeo_johnson_y_forward",
    "yeo_johnson_y_inverse",
    "yeo_johnson_y_domain",
    "box_cox_y_fit",
    "box_cox_y_forward",
    "box_cox_y_inverse",
    "box_cox_y_domain",
    "quantile_normal_y_fit",
    "quantile_normal_y_forward",
    "quantile_normal_y_inverse",
    "quantile_normal_y_domain",
    "chain_bivariate_then_unary_fit",
    "chain_bivariate_then_unary_forward",
    "chain_bivariate_then_unary_inverse",
    "chain_multi_stage_fit",
    "chain_multi_stage_forward",
    "chain_multi_stage_inverse",
]
