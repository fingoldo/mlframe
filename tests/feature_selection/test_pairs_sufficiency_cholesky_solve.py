"""The normal equations of the pair-sufficiency test are solved by Cholesky (symmetric positive definite: a Gram matrix plus a ridge), not by an LU ``np.linalg.solve`` that cost 13 ms a 100 x 100 system inside a fit. The statistics must not move."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_sufficiency as S


def test_the_out_of_fold_errors_equal_the_lu_solution(monkeypatch):
    """On a hat basis of a smooth target the Cholesky and the LU solutions of the same normal equations agree to the double-precision noise (the fold Gram matrices are shared, only the solver changes)."""
    rng = np.random.default_rng(0)
    n = 6000
    u = rng.random(n).astype(np.float32)
    basis = np.hstack([np.ones((n, 1), np.float32), S._hats(u, S.HATS_1D)])
    y = (np.sin(6 * u) + 0.3 * rng.standard_normal(n)).astype(np.float32)
    folds = rng.permutation(n) % S.FOLDS
    got_abs, got_sq = S._oof_errors(basis, y, folds)
    monkeypatch.setattr(S, "_solve_spd", lambda m, r: np.linalg.solve(m, r))
    ref_abs, ref_sq = S._oof_errors(basis, y, folds)
    np.testing.assert_allclose(got_abs, ref_abs, rtol=0, atol=1e-8)
    np.testing.assert_allclose(got_sq, ref_sq, rtol=0, atol=1e-8)


def test_a_matrix_that_is_not_positive_definite_falls_back_to_lu():
    """A symmetric indefinite matrix is still solved (the LU fallback), with the exact solution."""
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    rhs = np.array([2.0, 3.0])
    np.testing.assert_allclose(S._solve_spd(matrix, rhs), [3.0, 2.0])


@pytest.mark.parametrize("seed", [0, 1])
def test_the_pair_statistics_are_unchanged(seed, monkeypatch):
    """Full ``pair_regression_stats`` with the Cholesky solve equals the one with ``np.linalg.solve`` patched in."""
    rng = np.random.default_rng(seed)
    n = 5000
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    winner, y = np.sin(a) + b, ((np.sin(a) + b + 0.4 * rng.standard_normal(n)) > 0).astype(float)
    got = S.pair_regression_stats(winner, a, b, y)
    monkeypatch.setattr(S, "_solve_spd", lambda m, r: np.linalg.solve(m, r))
    ref = S.pair_regression_stats(winner, a, b, y)
    assert set(got) == set(ref)
    for key in got:
        assert got[key] == pytest.approx(ref[key], abs=1e-7, rel=1e-7), key
