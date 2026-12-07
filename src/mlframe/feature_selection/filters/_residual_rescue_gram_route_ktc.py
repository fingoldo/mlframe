"""Measured host route of the Gram matrix of the residual-rescue least squares (``_residual_rescue_fe._ols_solve``): the parallel njit pass or BLAS, chosen per machine by the row and column counts.

Until a measurement is stored the module's constants decide (``_NJIT_GRAM_MAX_P`` columns and ``_NJIT_GRAM_MAX_ROWS`` rows, read at call time). The forms return ``A'A`` and ``A'b`` as one array.
"""

from __future__ import annotations

import numpy as np
from pyutilz.performance.kernel_tuning.host_routing import host_route

from . import _residual_rescue_fe as _site

# literal-set-ok: grids of this route's own sweep, around the crossover the constants record (16 columns, 20k rows)
_SWEEP_ROWS = [5_000, 20_000, 100_000]
_SWEEP_COLUMNS = [4, 8, 16, 32, 64, 80]
_SALT = 1


def _sweep_inputs(dims: dict) -> tuple:
    """A standardised double-precision design of the cell's rows and columns and one target (fixed seed)."""
    rng = np.random.default_rng(0)
    n, p = int(dims["n"]), int(dims["p"])
    A = rng.standard_normal((n, p))
    return A, A @ rng.standard_normal(p) + rng.standard_normal(n)  # Intentional float64: the Gram matrix is formed in double precision


def gram_njit_form(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The parallel njit pass, packed."""
    G, rhs = _site._gram_rhs_njit_form(A, b)
    return np.concatenate([np.ravel(G), np.ravel(rhs)])


def gram_blas_form(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The BLAS products, packed."""
    return np.concatenate([np.ravel(A.T @ A), np.ravel(A.T @ b)])


def _fallback(n: int, p: int) -> str:
    """The constant rule: njit for a design of at most ``_NJIT_GRAM_MAX_P`` columns on at most ``_NJIT_GRAM_MAX_ROWS`` rows (read at call time)."""
    return "njit" if int(p) <= _site._NJIT_GRAM_MAX_P and int(n) <= _site._NJIT_GRAM_MAX_ROWS else "blas"


ROUTE = host_route(
    "rescue_gram", {"njit": gram_njit_form, "blas": gram_blas_form}, {"n": _SWEEP_ROWS, "p": _SWEEP_COLUMNS}, _sweep_inputs, _fallback, reference="blas", salt=_SALT, equiv_rtol=1e-8
)


def gram_route(rows: int, columns: int) -> str:  # audit-exempt: duplicate_function_body -- per-module hook of the twin and tuning-cache pattern over that module's own source, function and cache; the shared work lives in the helper it calls
    """``"njit"`` or ``"blas"``: the form to run for a design of ``rows`` x ``columns``."""
    return ROUTE.choose(n=int(rows), p=int(columns))


__all__ = ["ROUTE", "gram_route"]
