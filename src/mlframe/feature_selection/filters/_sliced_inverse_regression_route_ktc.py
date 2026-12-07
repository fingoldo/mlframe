"""Measured host route of the SIR moments (``_sliced_inverse_regression_fe._sir_fit``): the parallel njit passes or the BLAS form, chosen per machine by the row and column counts.

Until a measurement is stored the module's ``_NJIT_MAX_COLUMNS`` constant decides (read at call time). The forms return the mean, the covariance and the between-slice covariance as one array.
"""

from __future__ import annotations

import numpy as np
from pyutilz.performance.kernel_tuning.host_routing import host_route

from . import _sliced_inverse_regression_fe as _site

# literal-set-ok: grids of this route's own sweep, around the crossover the constant records (32 columns, 1M rows)
_SWEEP_ROWS = [20_000, 200_000, 1_000_000]
_SWEEP_COLUMNS = [4, 8, 16, 32, 48, 64]
_SLICES = 10
_SALT = 1


def _sweep_inputs(dims: dict) -> tuple:
    """A double-precision matrix of the cell's rows and columns and dense slice labels of ten slices (fixed seed)."""
    rng = np.random.default_rng(0)
    n, p = int(dims["n"]), int(dims["p"])
    X = rng.standard_normal((n, p))
    return X, rng.integers(0, _SLICES, n).astype(np.int64)


def _pack(parts: tuple) -> np.ndarray:
    """The three results as one vector."""
    return np.concatenate([np.ravel(a) for a in parts])


def sir_njit_form(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The njit moment passes, packed."""
    return _pack(_site._sir_moments_njit_form(X, labels, _SLICES))


def sir_blas_form(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The BLAS form, packed."""
    return _pack(_site._sir_moments_blas_form(X, labels, _SLICES))


def _fallback(n: int, p: int) -> str:
    """The constant rule: njit up to the module's ``_NJIT_MAX_COLUMNS`` columns, BLAS beyond (read at call time)."""
    return "njit" if int(p) <= _site._NJIT_MAX_COLUMNS else "blas"


ROUTE = host_route(
    "sir_moments", {"njit": sir_njit_form, "blas": sir_blas_form}, {"n": _SWEEP_ROWS, "p": _SWEEP_COLUMNS}, _sweep_inputs, _fallback, reference="blas", salt=_SALT, equiv_rtol=1e-8
)


def sir_moments_route(rows: int, columns: int) -> str:  # audit-exempt: duplicate_function_body -- per-module hook of the twin and tuning-cache pattern over that module's own source, function and cache; the shared work lives in the helper it calls
    """``"njit"`` or ``"blas"``: the form to run for a matrix of ``rows`` x ``columns``."""
    return ROUTE.choose(n=int(rows), p=int(columns))


__all__ = ["ROUTE", "sir_moments_route"]
