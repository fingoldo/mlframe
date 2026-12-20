"""Closed-form ridge fit of the FE accuracy gate's regression probe.

The gate fits ``Ridge(alpha=1.0)`` on a few standardised columns once per fold and per candidate. The solution is the one linear system ``(Xc'Xc + alpha I) w = Xc'yc`` on the centred
columns with the intercept ``mean(y) - mean(X) w``, which is what scikit-learn's dense Cholesky solver computes; solving it here skips the estimator's input validation and parameter handling,
which dominate a fit this small. A non-finite result returns ``None`` and the caller keeps the scikit-learn fit.
"""

from __future__ import annotations

import numpy as np
from mlframe._finite import all_finite
from numba import get_num_threads, njit, prange
from scipy import linalg as _sla

#: From this many columns the normal equations are solved by Cholesky (they are symmetric positive definite: the penalty is on the diagonal): measured on the development host, ``cho_factor + cho_solve`` takes 0.06 ms
#: against 1.59 ms for ``np.linalg.solve`` at 100 columns, 2.1 against 7.4 ms at 400 (the two agree to 1e-18), and is slower below about 16 columns.
CHOLESKY_MIN_COLUMNS = 16
#: Up to this many columns the centred normal equations come from the parallel njit passes (1.7 to 2.9 times BLAS at 4 to 16 columns on 20k to 2M rows); BLAS is faster at 64 columns.
NJIT_MAX_COLUMNS = 24


@njit(cache=True, nogil=True, parallel=True)
def _centred_normal_equations_njit(A, T, nchunk):
    """``(gram, rhs, x_mean, y_mean)`` of the centred columns ``A`` (rows, p) and targets ``T`` (rows, t), double-precision: the column means by one parallel pass over row chunks, then the centred cross-products of the upper triangle (mirrored at the end)."""
    n, p = A.shape
    t = T.shape[1]
    step = (n + nchunk - 1) // nchunk
    Sx = np.zeros((nchunk, p))  # Intentional float64: sums in double precision, the normal equations square the conditioning
    Sy = np.zeros((nchunk, t))  # Intentional float64: as above
    for c in prange(nchunk):
        for r in range(c * step, min(n, (c + 1) * step)):
            for i in range(p):
                Sx[c, i] += A[r, i]
            for k in range(t):
                Sy[c, k] += T[r, k]
    x_mean = Sx.sum(0) / n
    y_mean = Sy.sum(0) / n
    G = np.zeros((nchunk, p, p))  # Intentional float64: centred products in double precision
    R = np.zeros((nchunk, p, t))  # Intentional float64: as above
    for c in prange(nchunk):
        z = np.empty(p)  # Intentional float64: one centred row
        for r in range(c * step, min(n, (c + 1) * step)):
            for i in range(p):
                z[i] = A[r, i] - x_mean[i]
            for i in range(p):
                a = z[i]
                for j in range(i, p):
                    G[c, i, j] += a * z[j]
                for k in range(t):
                    R[c, i, k] += a * (T[r, k] - y_mean[k])
    gram = G.sum(0)
    for i in range(p):
        for j in range(i):
            gram[i, j] = gram[j, i]
    return gram, R.sum(0), x_mean, y_mean


def _centred_normal_equations_blas(A: np.ndarray, T: np.ndarray) -> "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]":
    """BLAS form of :func:`_centred_normal_equations`: the centred columns, then one matrix product for the Gram and one for the right-hand sides."""
    x_mean = A.mean(axis=0)
    y_mean = T.mean(axis=0)
    Ac = A - x_mean
    return Ac.T @ Ac, Ac.T @ (T - y_mean), x_mean, y_mean


def _centred_normal_equations(A: np.ndarray, T: np.ndarray) -> "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]":
    """``(gram, rhs, x_mean, y_mean)`` of double-precision columns ``A`` (rows, p) and targets ``T`` (rows, t): the parallel njit passes or BLAS, as the machine's measured route says
    (``_fe_probe_ridge_route_ktc``; until it is measured, the njit passes up to ``NJIT_MAX_COLUMNS`` columns)."""
    from ._fe_probe_ridge_route_ktc import normal_equations_route

    if normal_equations_route(A.shape[0], A.shape[1]) == "njit":
        return _centred_normal_equations_njit(np.ascontiguousarray(A), np.ascontiguousarray(T), 4 * get_num_threads())  # type: ignore[no-any-return]
    return _centred_normal_equations_blas(A, T)


def fit_ridge_closed_form(X: np.ndarray, y: np.ndarray, alpha: float) -> "tuple[np.ndarray, float] | None":
    """``(weights, intercept)`` of the ridge fit of ``y`` on ``X`` with penalty ``alpha`` (intercept unpenalised), or ``None`` when the system is singular or the result is not finite."""
    # Intentional float64: the normal equations square the conditioning of the columns, so they are formed and solved in double precision
    A = np.asarray(X, dtype=np.float64)
    # Intentional float64: normal equations square the conditioning of the columns
    t = np.asarray(y, dtype=np.float64).ravel()
    gram, rhs2, x_mean, y_means = _centred_normal_equations(A, t[:, None])
    y_mean = float(y_means[0])
    rhs = rhs2[:, 0]
    gram[np.diag_indices_from(gram)] += float(alpha)
    w = None
    if gram.shape[0] >= CHOLESKY_MIN_COLUMNS:
        try:
            w = _sla.cho_solve(_sla.cho_factor(gram, lower=True, check_finite=False), rhs, check_finite=False)
        except (np.linalg.LinAlgError, _sla.LinAlgError):  # not positive definite (non-finite entries): the general solver decides
            w = None
    if w is None:
        try:
            w = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:  # best-effort: None is the singular signal; each caller then solves by least squares or ScaledRidge
            return None
    if not all_finite(w):
        return None
    return w, y_mean - float(x_mean @ w)


def fit_ridge_closed_form_multi(X: np.ndarray, Y: np.ndarray, alpha: float) -> "tuple[np.ndarray, np.ndarray] | None":
    """``(weights (columns, targets), intercepts (targets,))`` of the ridge fits of every column of ``Y`` on ``X``: the normal equations are formed and factorised once and solved for all targets together.

    Each column equals ``fit_ridge_closed_form(X, Y[:, j], alpha)`` (the same centred system); ``None`` when the system is singular or the result is not finite.
    """
    # Intentional float64: the normal equations square the conditioning of the columns, so they are formed and solved in double precision
    A = np.asarray(X, dtype=np.float64)
    # Intentional float64: normal equations square the conditioning of the columns
    T = np.asarray(Y, dtype=np.float64)
    if T.ndim == 1:
        T = T[:, None]
    gram, rhs, x_mean, y_mean = _centred_normal_equations(A, T)
    gram[np.diag_indices_from(gram)] += float(alpha)
    w = None
    if gram.shape[0] >= CHOLESKY_MIN_COLUMNS:
        try:
            w = _sla.cho_solve(_sla.cho_factor(gram, lower=True, check_finite=False), rhs, check_finite=False)
        except (np.linalg.LinAlgError, _sla.LinAlgError):
            w = None
    if w is None:
        try:
            w = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:  # best-effort: a singular probe design means no ridge fit; the caller reads None as no candidate, the same outcome as a rejected fit
            return None
    if not all_finite(w):
        return None
    return w, y_mean - x_mean @ w
