"""Kernel-tuning entry of the lasso / elastic-net pre-selection fit (``_orthogonal_lasso_fe`` and ``_orthogonal_elasticnet_fe``): scrub, z-score and fit the stacked design against one or more targets and return
``|coef|`` as a ``(p, k)`` matrix. The host side is the numpy scrub + standardisation and the njit coordinate descent (``_elastic_net_cd``); the device side runs the O(n p) part on the card
(``_orthogonal_elastic_net_gram_twin_gpu``) and the same Gram coordinate descent on the host. The key is the row count; the host answer stands when the device declines.
"""

from __future__ import annotations

import logging

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from . import _elastic_net_cd as _cd
from ._orthogonal_elastic_net_gram_twin_gpu import standardized_gram
from ._ktc_entry import column_entry

logger = logging.getLogger(__name__)

_MAX_ITER = 5000
_TOL = 1e-9
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [20_000, 100_000, 400_000]
_SWEEP_P = 100
_SWEEP_ALPHA = 0.01


def _host(X, Y, alpha, l1_ratio, standardize) -> np.ndarray:
    """``|coef|`` ``(p, k)`` of the scrubbed design on the host (the path the two modules had before the device twin existed)."""
    X_arr = np.asarray(X, dtype=np.float64)  # Intentional float64: standardising a float32 cast loses columns with a large offset
    Y_arr = np.asarray(Y, dtype=np.float64)  # Intentional float64: the target statistic input of the solver
    if Y_arr.ndim == 1:
        Y_arr = Y_arr[:, None]
    X_clean = np.where(np.isfinite(X_arr), X_arr, 0.0)
    if bool(standardize):
        col_mean = X_clean.mean(axis=0, keepdims=True)
        col_std = X_clean.std(axis=0, keepdims=True)
        safe_std = np.where(col_std > 1e-12, col_std, 1.0)
        X_scaled = (X_clean - col_mean) / safe_std
        const_mask = (col_std <= 1e-12).ravel()
        if const_mask.any():
            X_scaled[:, const_mask] = 0.0
    else:
        X_scaled = X_clean
    out = np.zeros((X_scaled.shape[1], Y_arr.shape[1]), dtype=np.float64)  # Intentional float64: coefficient statistic
    for j in range(Y_arr.shape[1]):
        coef, converged = _cd.elastic_net_coef(X_scaled, Y_arr[:, j], float(alpha), float(l1_ratio), max_iter=_MAX_ITER)
        if not converged:
            log_throttle(logger, "elastic_net_not_converged", logging.WARNING, "elastic net did not converge in max_iter=%d (alpha=%s, l1_ratio=%s); |coef| feature scores may be unreliable.", _MAX_ITER, alpha, l1_ratio)
        out[:, j] = np.abs(coef)
    return out


def _dev(X, Y, alpha, l1_ratio, standardize):
    """``|coef|`` ``(p, k)`` from the device Gram and the host coordinate descent (``None`` when the device cannot take the design)."""
    X_arr = np.asarray(X)
    Y_arr = np.asarray(Y, dtype=np.float64)  # Intentional float64: the target statistic input of the solver
    if Y_arr.ndim == 1:
        Y_arr = Y_arr[:, None]
    got = standardized_gram(X_arr, Y_arr, standardize=bool(standardize))
    if got is None:
        return None
    gram, q, n = got
    p, k = int(gram.shape[0]), int(q.shape[1])
    out = np.zeros((p, k), dtype=np.float64)  # Intentional float64: coefficient statistic
    for j in range(k):
        w = np.zeros(p)
        _, converged = _cd._cd_gram_kernel(gram, np.ascontiguousarray(q[:, j]), float(alpha), float(l1_ratio), float(n), _MAX_ITER, _TOL, w)
        if not converged:
            log_throttle(logger, "elastic_net_not_converged", logging.WARNING, "elastic net did not converge in max_iter=%d (alpha=%s, l1_ratio=%s); |coef| feature scores may be unreliable.", _MAX_ITER, alpha, l1_ratio)
        out[:, j] = np.abs(w)
    return out


def _sweep_inputs(dims: dict) -> tuple:
    """A design with a few non-finite values and a constant column, and a target that depends on two of the columns (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    X = rng.standard_normal((n, _SWEEP_P))
    X[::53, 0] = np.nan
    X[:, 3] = 2.0
    y = (X[:, 1] * 1.5 + 0.8 * np.nan_to_num(X[:, 5]) + rng.standard_normal(n) > 0).astype(np.float64)  # Intentional float64: the target statistic input of the solver
    return X, y[:, None], _SWEEP_ALPHA, 1.0, True


_SPEC, _auto = column_entry(__name__, "elastic_net_abs_coef_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-3, atol=1e-4, salt=1)


def elastic_net_abs_coef_auto(X: np.ndarray, Y: np.ndarray, alpha: float, l1_ratio: float, standardize: bool) -> np.ndarray:
    """``|coef|`` ``(p, k)`` of the elastic net of every column of ``Y`` on the scrubbed ``X``, on the side the cache picks for the row count."""
    return _auto(X, Y, alpha, l1_ratio, standardize)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "elastic_net_abs_coef_auto"]
