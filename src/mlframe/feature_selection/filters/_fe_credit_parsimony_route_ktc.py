"""Measured host route of ``_fe_credit_parsimony.oof_squared_error``: the parallel njit ridge pass or the BLAS form, chosen per machine by the column count of the design.

The rule it replaces was the constant ``_NJIT_MAX_COLUMNS`` (the module's, read at call time: it stays the answer while no measurement is stored, and a test that sets it still decides). The
design the pass sees has ``MAX_ROWS`` rows at most (a seeded draw above it), so the sweep fixes the rows there and sweeps the columns. Both forms return the per-row squared errors.
"""

from __future__ import annotations

import numpy as np
from numba import get_num_threads
from pyutilz.performance.kernel_tuning.host_routing import host_route

from . import _fe_credit_parsimony as _site

# literal-set-ok: column grid of this route's own sweep, chosen around the crossover the constant records (64) and the BLAS side beyond it
_SWEEP_COLUMNS = [2, 6, 12, 24, 48, 64, 90, 128, 192]
_SALT = 1


def _sweep_inputs(dims: dict) -> tuple:
    """A standardised design of the cell's column count on ``MAX_ROWS`` rows, a linear target with noise and fold ids (fixed seed)."""
    rng = np.random.default_rng(0)
    n, k = int(_site.MAX_ROWS), int(dims["k"])
    design = rng.standard_normal((n, k))
    y = design @ rng.standard_normal(k) + 0.5 * rng.standard_normal(n)  # Intentional float64: the sweep target is formed in double
    return design, y, rng.permutation(n) % _site.FOLDS


def oof_njit_form(design: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """The parallel njit ridge pass."""
    from ._numba_utils_fe_kernels import oof_squared_error_njit

    # Intentional float64: the ridge system is formed and solved in double precision, as the BLAS form does
    return np.asarray(
        oof_squared_error_njit(
            # Intentional float64: the host forms solve in double precision, so the sweep inputs are double
            np.ascontiguousarray(design, dtype=np.float64),
            # Intentional float64: the host forms solve in double precision, so the sweep inputs are double
            np.ascontiguousarray(y, dtype=np.float64),
            np.ascontiguousarray(folds, dtype=np.int64),
            _site.RIDGE,
            _site.FOLDS,
            4 * get_num_threads(),
        )
    )


def oof_blas_form(design: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """The BLAS form."""
    return _site._oof_squared_error_blas(design, y, folds)


def _fallback(k: int) -> str:
    """The constant rule: the njit pass up to the module's ``_NJIT_MAX_COLUMNS`` columns, BLAS beyond (read at call time)."""
    return "njit" if int(k) <= _site._NJIT_MAX_COLUMNS else "blas"


ROUTE = host_route(
    "oof_squared_error", {"njit": oof_njit_form, "blas": oof_blas_form}, {"k": _SWEEP_COLUMNS}, _sweep_inputs, _fallback, reference="blas", salt=_SALT, equiv_rtol=1e-8
)


def oof_route(columns: int) -> str:
    """``"njit"`` or ``"blas"``: the form to run for a design of ``columns`` columns."""
    return ROUTE.choose(k=int(columns))


__all__ = ["ROUTE", "oof_route"]
