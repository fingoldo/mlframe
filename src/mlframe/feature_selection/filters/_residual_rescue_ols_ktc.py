"""Kernel-tuning entries of the least-squares solvers of ``_residual_rescue_fe``: ``_ols_solve`` (design and target, keyed by the design rows) and ``_solve_normal_equations`` (a Gram system, keyed
by its order). Host numpy against the device twin, swept in every placement."""

from __future__ import annotations

import numpy as np

from ._ktc_entry import column_entry
from ._residual_rescue_fe import _ols_solve as _host_ols
from ._residual_rescue_fe import _solve_normal_equations as _host_gram
from ._residual_rescue_fe_twin_gpu import ols_solve_dev as _dev_ols
from ._residual_rescue_fe_twin_gpu import solve_normal_equations_dev as _dev_gram

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_ORDERS = [8, 32, 96]
_SWEEP_COLS = 8


def _sweep_inputs(dims: dict) -> tuple:
    """A standardised well-conditioned design of ``_SWEEP_COLS`` columns and a noisy linear target (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    A = rng.standard_normal((n, _SWEEP_COLS))
    return A, A @ np.linspace(-1.0, 1.0, _SWEEP_COLS) + 0.1 * rng.standard_normal(n)


def _sweep_gram_inputs(dims: dict) -> tuple:
    """A Gram matrix of order ``n_samples`` (well conditioned) and a right-hand side (fixed seed)."""
    rng = np.random.default_rng(0)
    p = int(dims["n_samples"])
    A = rng.standard_normal((3 * p, p))
    return A.T @ A / (3 * p), rng.standard_normal(p)


_SPEC, _auto = column_entry(__name__, "residual_rescue_ols_backend", _host_ols, _dev_ols, _sweep_inputs, _SWEEP_ROWS, rtol=1e-6, atol=1e-9, salt=1)
_SPEC_GRAM, _auto_gram = column_entry(__name__, "residual_rescue_gram_backend", _host_gram, _dev_gram, _sweep_gram_inputs, _SWEEP_ORDERS, rtol=1e-6, atol=1e-9, salt=1)


def ols_solve_auto(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Least-squares coefficients of the design ``A`` for ``B`` on the side the cache picks for the row count."""
    return _auto(A, B)  # type: ignore[no-any-return]


def solve_normal_equations_auto(G: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solution of the Gram system ``G w = rhs`` on the side the cache picks for its order."""
    return _auto_gram(G, rhs)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SPEC_GRAM", "_SWEEP_ROWS", "_SWEEP_ORDERS", "ols_solve_auto", "solve_normal_equations_auto"]
