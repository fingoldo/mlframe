"""Device least-squares solvers match the host ``_ols_solve`` and ``_solve_normal_equations`` for two seeds, on a well-conditioned design and a near-collinear one; max abs errors are printed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._residual_rescue_fe import _ols_solve, _solve_normal_equations
from mlframe.feature_selection.filters._residual_rescue_fe_twin_gpu import ols_solve_dev, solve_normal_equations_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _design(seed, rows=3000, p=8, collinear=False):
    """A standardised design with an intercept, optionally with a column that nearly duplicates another, and a target."""
    rng = np.random.default_rng(seed)
    A = np.column_stack([np.ones(rows), rng.normal(size=(rows, p - 1))])
    if collinear:
        A[:, -1] = A[:, 1] + 1e-9 * rng.normal(size=rows)
    beta = rng.normal(size=p)
    B = A @ beta + 0.1 * rng.normal(size=rows)
    return A.astype(np.float64), B.astype(np.float64)  # Intentional float64: host reference values


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("collinear", [False, True])
def test_ols_solve_device_matches_host(seed, collinear):
    """Device OLS solve matches the host solve on random and collinear designs with max abs error below 1e-6."""
    _needs_gpu()
    A, B = _design(seed, collinear=collinear)
    host = np.asarray(_ols_solve(A, B))
    dev = ols_solve_dev(A, B)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} collinear {collinear} ols max abs error {max_err}")
    assert max_err < 1e-6


@pytest.mark.parametrize("seed", [0, 1])
def test_solve_normal_equations_device_matches_host(seed):
    """Device normal-equation solve matches the host solver on the Gram system of a random design."""
    _needs_gpu()
    A, B = _design(seed)
    G = A.T @ A
    rhs = A.T @ B
    host = np.asarray(_solve_normal_equations(G, rhs))
    dev = solve_normal_equations_dev(G, rhs)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} normal equations max abs error {max_err}")
    assert max_err < 1e-8
