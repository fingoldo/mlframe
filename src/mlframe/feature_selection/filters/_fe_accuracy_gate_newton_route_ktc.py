"""Measured host route of the Newton probe (``_fe_accuracy_gate_newton.fit_logistic_ridge_newton``): the serial njit kernel, the kernel with its gradient and Hessian formed by parallel row chunks, or the
BLAS Hessian, chosen per machine by the row and column counts.

Until a measurement is stored the module's constants decide (``_BLAS_MIN_COLUMNS`` columns for BLAS, else ``_PARALLEL_MIN_WORK`` of ``n p^2`` for the parallel kernel; read at call time). The forms are
whole fits and return the weights and the intercept as one vector (NaN when the fit does not converge).
"""

from __future__ import annotations

import numpy as np
from numba import get_num_threads
from pyutilz.performance.kernel_tuning.host_routing import host_route

from . import _fe_accuracy_gate_newton as _site

# literal-set-ok: grids of this route's own sweep, around the crossovers the constants record (200 columns; n p^2 of 5e5)
_SWEEP_ROWS = [5_000, 20_000, 100_000]
_SWEEP_COLUMNS = [5, 17, 65, 150, 250]  # columns of the design with its intercept
_SALT = 1


def _sweep_inputs(dims: dict) -> tuple:
    """The design with its intercept column and a 0/1 target of the cell's size (fixed seed)."""
    rng = np.random.default_rng(0)
    n, p = int(dims["n"]), int(dims["p"])
    X = rng.standard_normal((n, p - 1))
    z = X @ (rng.standard_normal(p - 1) / np.sqrt(p))
    A = np.ascontiguousarray(np.concatenate([X, np.ones((n, 1))], axis=1))
    return A, (z + rng.logistic(size=n) > 0).astype(np.float64)  # Intentional float64: the Newton solve is in double precision


def _fit(kind: str, A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The whole fit by one form: the weights and the intercept, NaN when it does not converge."""
    w = np.zeros(A.shape[1])
    try:
        if kind == "blas":
            ok = _site._newton_blas(A, y, 1.0, int(_site._MAX_ITER), float(_site._GRAD_TOL), w)
        else:
            nchunk = 4 * get_num_threads() if kind == "parallel" else 1
            ok = _site._newton_kernel(A, y, 1.0, int(_site._MAX_ITER), float(_site._GRAD_TOL), w, nchunk)
    except np.linalg.LinAlgError:  # audit-exempt: non_neutral_except_fallback -- the fallback is the host path, which returns the same values as the device twin
        ok = False
    return w if ok else np.full(A.shape[1], np.nan)


def newton_serial_form(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The serial njit kernel."""
    return _fit("serial", A, y)


def newton_parallel_form(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The kernel with parallel row chunks."""
    return _fit("parallel", A, y)


def newton_blas_form(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The BLAS Hessian."""
    return _fit("blas", A, y)


def _fallback(n: int, p: int) -> str:
    """The constant rule (read at call time): BLAS from ``_BLAS_MIN_COLUMNS`` columns, else the parallel kernel from ``_PARALLEL_MIN_WORK`` of ``n p^2``, else the serial one."""
    if int(p) >= _site._BLAS_MIN_COLUMNS:
        return "blas"
    return "parallel" if float(n) * float(p) ** 2 >= _site._PARALLEL_MIN_WORK else "serial"


ROUTE = host_route(
    "newton_probe",
    {"serial": newton_serial_form, "parallel": newton_parallel_form, "blas": newton_blas_form},
    {"n": _SWEEP_ROWS, "p": _SWEEP_COLUMNS},
    _sweep_inputs,
    _fallback,
    reference="blas",
    salt=_SALT,
    equiv_rtol=1e-6,
    equiv_atol=1e-8,
    repeats=3,
)


def newton_route(rows: int, columns: int) -> str:
    """``"serial"``, ``"parallel"`` or ``"blas"``: the form to run for a design of ``rows`` x ``columns`` (the intercept column included)."""
    return ROUTE.choose(n=int(rows), p=int(columns))


__all__ = ["ROUTE", "newton_route"]
