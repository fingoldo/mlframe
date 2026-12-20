"""Newton fit of the binary L2-penalised logistic probe used by the FE accuracy gate.

The gate fits ``LogisticRegression(C=1.0)`` on a few standardised columns once per fold and per candidate (about 14 ms per fit, almost all of it the scikit-learn and lbfgs call glue around a
four-column problem). The objective is strictly convex (a ridge term on the weights, free intercept), so its optimum is unique and a Newton iteration reaches it in a handful of steps at about a
twentieth of the cost. A fit that does not converge, or whose weights are not finite, returns ``None`` and the caller keeps the scikit-learn fit, so this path never decides what the exact one could not.
"""

from __future__ import annotations

import logging

import numpy as np
from mlframe._finite import all_finite
from numba import config as numba_config
from numba import get_num_threads, njit, prange

logger = logging.getLogger(__name__)

_MAX_ITER = 30
_GRAD_TOL = 1e-8


def _objective(z: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> float:
    """Penalised negative log-likelihood ``sum(log(1 + e^z) - y z) + lam / 2 * |w|^2`` (intercept not penalised)."""
    return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * float(np.dot(w[:-1], w[:-1])))


@njit(cache=True, nogil=True)
def _gradient_and_hessian(A: np.ndarray, y: np.ndarray, z: np.ndarray, w: np.ndarray, lam: float) -> tuple:
    """Penalised gradient and (lower-triangle mirrored) Hessian of the logistic objective at the scores ``z``."""
    n, p = A.shape
    grad = np.zeros(p)
    hess = np.zeros((p, p))
    for i in range(n):
        mu = 1.0 / (1.0 + np.exp(-z[i]))
        r = mu - y[i]
        s = mu * (1.0 - mu)
        for a in range(p):
            grad[a] += A[i, a] * r
            sa = s * A[i, a]
            for b in range(a + 1):
                hess[a, b] += sa * A[i, b]
    for a in range(p - 1):
        grad[a] += lam * w[a]
    for a in range(p):
        for b in range(a):
            hess[b, a] = hess[a, b]
        hess[a, a] += 1e-12 + (lam if a < p - 1 else 0.0)
    return grad, hess


@njit(cache=True, nogil=True, parallel=True)
def _gradient_and_hessian_par(A: np.ndarray, y: np.ndarray, z: np.ndarray, w: np.ndarray, lam: float, nchunk: int) -> tuple:
    """:func:`_gradient_and_hessian` with the rows split into ``nchunk`` chunks accumulated in parallel (lower triangle per chunk, summed and mirrored at the end)."""
    n, p = A.shape
    step_rows = (n + nchunk - 1) // nchunk
    gc = np.zeros((nchunk, p))
    hc = np.zeros((nchunk, p, p))
    for c in prange(nchunk):
        for i in range(c * step_rows, min(n, (c + 1) * step_rows)):
            mu = 1.0 / (1.0 + np.exp(-z[i]))
            r = mu - y[i]
            s = mu * (1.0 - mu)
            for a in range(p):
                gc[c, a] += A[i, a] * r
                sa = s * A[i, a]
                for b in range(a + 1):
                    hc[c, a, b] += sa * A[i, b]
    grad = gc.sum(0)
    hess = hc.sum(0)
    for a in range(p - 1):
        grad[a] += lam * w[a]
    for a in range(p):
        for b in range(a):
            hess[b, a] = hess[a, b]
        hess[a, a] += 1e-12 + (lam if a < p - 1 else 0.0)
    return grad, hess


@njit(cache=True, nogil=True)
def _penalised_loss(z: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> float:
    """Penalised negative log-likelihood at the scores ``z`` (intercept not penalised)."""
    total = 0.0
    for i in range(z.shape[0]):
        zi = z[i]
        total += (max(zi, 0.0) + np.log1p(np.exp(-abs(zi)))) - y[i] * zi
    pen = 0.0
    for a in range(w.shape[0] - 1):
        pen += w[a] * w[a]
    return total + 0.5 * lam * pen


@njit(cache=True, nogil=True)
def _newton_kernel(A: np.ndarray, y: np.ndarray, lam: float, max_iter: int, grad_tol: float, w_out: np.ndarray, nchunk: int = 1) -> bool:
    """The Newton iteration of :func:`fit_logistic_ridge_newton` in one GIL-free kernel; the optimum is written to ``w_out`` (weights, then the intercept); False when it does not converge.
    ``nchunk > 1`` forms the gradient and the Hessian by that many parallel row chunks."""
    n, p = A.shape
    w = np.zeros(p)
    z: np.ndarray = np.zeros(n)
    f = n * np.log(2.0)  # sum of log(1 + e^0) - y * 0 at w = 0
    tol = grad_tol * max(1.0, float(n)) ** 0.5
    for _ in range(max_iter):
        if nchunk > 1:
            grad, hess = _gradient_and_hessian_par(A, y, z, w, lam, nchunk)
        else:
            grad, hess = _gradient_and_hessian(A, y, z, w, lam)
        if np.max(np.abs(grad)) < tol:
            w_out[:] = w
            return True
        step = np.linalg.solve(hess, grad)
        t = 1.0
        accepted = False
        for _ in range(12):
            w_new = w - t * step
            z_new = A @ w_new
            f_new = _penalised_loss(z_new, y, w_new, lam)
            if f_new <= f + 1e-11 * abs(f):
                accepted = True
                break
            t *= 0.5
        if not accepted:
            return False
        w = w_new
        z = z_new
        f = f_new
    return False


@njit(cache=True, nogil=True)
def _residual_and_curvature(z: np.ndarray, y: np.ndarray) -> tuple:
    """``(mu - y, mu (1 - mu))`` at the scores ``z`` in one pass (no temporaries of the logistic function)."""
    n = z.shape[0]
    r = np.empty(n)
    s = np.empty(n)
    for i in range(n):
        mu = 1.0 / (1.0 + np.exp(-z[i]))
        r[i] = mu - y[i]
        s[i] = mu * (1.0 - mu)
    return r, s


def _residual_and_curvature_np(z: np.ndarray, y: np.ndarray) -> tuple:
    """NumPy twin of :func:`_residual_and_curvature` for ``NUMBA_DISABLE_JIT=1`` (the element loop would run in Python): the same values to the last bit or two. NumPy's
    vectorised ``exp`` (its own SIMD code on Linux) and the scalar ``exp`` of the compiled loop may differ in the last bit, as on the Linux CI runners."""
    mu = 1.0 / (1.0 + np.exp(-z))
    return mu - y, mu * (1.0 - mu)


if numba_config.DISABLE_JIT:
    # the one-pass kernel is 1.8x the three-temporary expression at 200000 to 2000000 rows (the rows the BLAS path runs at); only the interpreter run takes the twin
    _residual_and_curvature = _residual_and_curvature_np


def _newton_blas(A: np.ndarray, y: np.ndarray, lam: float, max_iter: int, grad_tol: float, w_out: np.ndarray) -> bool:
    """:func:`_newton_kernel` with the Hessian ``A^T diag(s) A`` formed by one BLAS product per iteration: the kernel's scalar triple loop is O(n p^2) on one core, which loses to BLAS from about
    ``n p^2`` of 1e8 up. The iteration, the line search and the stopping rule are the kernel's; the optimum is written to ``w_out``; False when it does not converge.
    """
    n, p = A.shape
    reg = np.full(p, lam)
    reg[-1] = 0.0  # the intercept is not penalised
    w: np.ndarray = np.zeros(p)
    z: np.ndarray = np.zeros(n)
    f = n * np.log(2.0)
    tol = grad_tol * max(1.0, float(n)) ** 0.5
    for _ in range(max_iter):
        r, s = _residual_and_curvature(z, y)
        grad = A.T @ r + reg * w
        if np.max(np.abs(grad)) < tol:
            w_out[:] = w
            return True
        root = A * np.sqrt(s)[:, None]
        hess = root.T @ root  # the same buffer on both sides: BLAS forms the symmetric product, half the work of A^T (s A)
        hess[np.diag_indices(p)] += reg + 1e-12
        step = np.linalg.solve(hess, grad)
        t = 1.0
        accepted = False
        for _ in range(12):
            w_new = w - t * step
            z_new = A @ w_new
            f_new = _objective(z_new, y, w_new, lam)
            if f_new <= f + 1e-11 * abs(f):
                accepted = True
                break
            t *= 0.5
        if not accepted:
            return False
        w, z, f = w_new, z_new, f_new
    return False


_BLAS_MIN_COLUMNS = 200
"""From this many columns the BLAS Hessian beats the parallel row-chunk kernel (measured on a 4-core / 8-thread host: 30000 x 200 takes 543 ms by BLAS against 673 ms, 10000 x 300 ties, 100000 x 150 takes 1051 ms against 1378 ms)."""
_PARALLEL_MIN_WORK = 5e5
"""``n p^2`` from which the parallel kernel beats the serial one (5000 x 5 = 1.2e5 ties, 20000 x 5 = 5e5 is 12% faster, 20000 x 20 is 2 times faster)."""


def fit_logistic_ridge_newton(X: np.ndarray, y01: np.ndarray, C: float = 1.0) -> "tuple[np.ndarray, float] | None":
    """``(weights, intercept)`` of the L2 logistic fit with inverse strength ``C`` on columns ``X`` and 0/1 labels, or ``None`` when Newton does not converge to a finite optimum (the GIL-free kernel form of the NumPy twin)."""
    # Intentional float64: the optimum is solved in double so the stop test (gradient 1e-8) is meaningful for float32 inputs
    A = np.ascontiguousarray(np.concatenate([np.asarray(X, dtype=np.float64), np.ones((X.shape[0], 1), dtype=np.float64)], axis=1))
    y = np.ascontiguousarray(y01, dtype=np.float64)  # Intentional float64: the Newton solve is in double precision
    w = np.zeros(A.shape[1])
    import numba

    try:
        from ._fe_accuracy_gate_newton_route_ktc import newton_route

        # Under NUMBA_DISABLE_JIT the scalar njit kernel runs as Python loops over every row and triple; the BLAS form is the same iteration in numpy.
        route = "blas" if numba.config.DISABLE_JIT else newton_route(A.shape[0], A.shape[1])  # the machine's measured route; until it is measured, the two constants below decide
        if route == "blas":
            converged = _newton_blas(A, y, 1.0 / float(C), int(_MAX_ITER), float(_GRAD_TOL), w)
        else:
            nchunk = 4 * get_num_threads() if route == "parallel" else 1
            converged = _newton_kernel(A, y, 1.0 / float(C), int(_MAX_ITER), float(_GRAD_TOL), w, nchunk)
    except np.linalg.LinAlgError:
        logger.debug("logistic Newton probe: singular Hessian, the scikit-learn fit decides")
        return None
    if not converged or not all_finite(w):
        return None
    return w[:-1].copy(), float(w[-1])


def fit_logistic_ridge_newton_numpy(X: np.ndarray, y01: np.ndarray, C: float = 1.0) -> "tuple[np.ndarray, float] | None":
    """NumPy twin of :func:`fit_logistic_ridge_newton` (the reference the kernel is tested against): ``(weights, intercept)`` of the L2 logistic fit with inverse strength ``C`` on columns ``X`` and 0/1 labels, or ``None`` when Newton does not converge to a finite optimum."""
    # Intentional float64: the optimum is solved in double so the stop test (gradient 1e-8) is meaningful for float32 inputs
    A = np.concatenate([np.asarray(X, dtype=np.float64), np.ones((X.shape[0], 1), dtype=np.float64)], axis=1)
    # Intentional float64: the Newton solve is in double precision (normal equations of a few columns)
    y = np.asarray(y01, dtype=np.float64)
    p = A.shape[1]
    lam = 1.0 / float(C)
    reg = np.full(p, lam)
    reg[-1] = 0.0
    w: np.ndarray = np.zeros(p)
    z: np.ndarray = A @ w
    f = _objective(z, y, w, lam)
    for _ in range(_MAX_ITER):
        mu = 1.0 / (1.0 + np.exp(-z))
        grad = A.T @ (mu - y) + reg * w
        if float(np.max(np.abs(grad))) < _GRAD_TOL * max(1.0, float(A.shape[0])) ** 0.5:
            return (w[:-1].copy(), float(w[-1])) if all_finite(w) else None
        s = mu * (1.0 - mu)
        hess = (A.T * s) @ A
        hess[np.diag_indices(p)] += reg + 1e-12
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            logger.debug("logistic Newton probe: singular Hessian, the scikit-learn fit decides")
            return None
        t = 1.0
        for _ in range(12):
            w_new = w - t * step
            z_new: np.ndarray = A @ w_new
            f_new = _objective(z_new, y, w_new, lam)
            if f_new <= f + 1e-11 * abs(f):  # the same acceptance rule as the numba kernel and the BLAS path
                break
            t *= 0.5
        else:
            return None
        w, z, f = w_new, z_new, f_new
    return None
