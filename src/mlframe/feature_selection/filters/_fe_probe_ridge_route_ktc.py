"""Measured host route of ``_fe_probe_ridge._centred_normal_equations``: the parallel njit passes or the BLAS form, chosen per machine by the row and column counts of the design.

Until a measurement is stored the module's ``NJIT_MAX_COLUMNS`` constant decides (read at call time). The forms return the Gram matrix, the right-hand side and the means as one array.
"""

from __future__ import annotations

import numpy as np
from numba import get_num_threads
from pyutilz.performance.kernel_tuning.host_routing import host_route

from . import _fe_probe_ridge as _site

# literal-set-ok: grids of this route's own sweep, around the crossover the constant records (24 columns, 20k to 2M rows)
_SWEEP_ROWS = [20_000, 200_000, 1_000_000]
_SWEEP_COLUMNS = [4, 8, 16, 24, 32, 48, 64]
_SALT = 1


def _sweep_inputs(dims: dict) -> tuple:
    """A double-precision design of the cell's rows and columns and one target (fixed seed)."""
    rng = np.random.default_rng(0)
    n, p = int(dims["n"]), int(dims["p"])
    A = rng.standard_normal((n, p))
    return A, (A @ rng.standard_normal(p) + rng.standard_normal(n))[:, None]  # Intentional float64: the normal equations are formed in double precision


def _pack(parts: tuple) -> np.ndarray:
    """The four results as one vector."""
    gram, rhs, x_mean, y_mean = parts
    return np.concatenate([np.ravel(gram), np.ravel(rhs), np.ravel(x_mean), np.ravel(y_mean)])


def normal_equations_njit_form(A: np.ndarray, T: np.ndarray) -> np.ndarray:
    """The parallel njit passes, packed."""
    return _pack(_site._centred_normal_equations_njit(np.ascontiguousarray(A), np.ascontiguousarray(T), 4 * get_num_threads()))


def normal_equations_blas_form(A: np.ndarray, T: np.ndarray) -> np.ndarray:
    """The BLAS form, packed."""
    return _pack(_site._centred_normal_equations_blas(A, T))


def _fallback(n: int, p: int) -> str:
    """The constant rule: njit up to the module's ``NJIT_MAX_COLUMNS`` columns, BLAS beyond (read at call time); the rows do not matter to it."""
    return "njit" if int(p) <= _site.NJIT_MAX_COLUMNS else "blas"


ROUTE = host_route(
    "probe_ridge_normal_equations",
    {"njit": normal_equations_njit_form, "blas": normal_equations_blas_form},
    {"n": _SWEEP_ROWS, "p": _SWEEP_COLUMNS},
    _sweep_inputs,
    _fallback,
    reference="blas",
    salt=_SALT,
    equiv_rtol=1e-8,
)


def normal_equations_route(rows: int, columns: int) -> str:  # audit-exempt: duplicate_function_body -- per-module hook of the twin and tuning-cache pattern over that module's own source, function and cache; the shared work lives in the helper it calls
    """``"njit"`` or ``"blas"``: the form to run for a design of ``rows`` x ``columns``."""
    return ROUTE.choose(n=int(rows), p=int(columns))


__all__ = ["ROUTE", "normal_equations_route"]
