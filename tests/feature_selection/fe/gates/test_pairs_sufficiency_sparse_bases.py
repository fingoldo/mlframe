"""The sparse hat bases of the pair sufficiency test hold the values of the dense ``_hats`` bases, and the statistics equal the dense computation."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_sufficiency as S


def _all_bases(u_win, u_a, u_b):
    """The three design matrices of the test: the smooth of the winner and the two operand smooths."""
    return {"g": S._g_basis(u_win), **S._operand_bases(u_a, u_b)}


def _dense_bases(u_win: np.ndarray, u_a: np.ndarray, u_b: np.ndarray) -> dict:
    """The design matrices of the original dense construction."""
    one = np.ones((u_win.size, 1), dtype=np.float32)
    hats_a, hats_b = S._hats(u_a, S.HATS_2D), S._hats(u_b, S.HATS_2D)
    return {
        "g": np.hstack([one, S._hats(u_win, S.HATS_1D)]),
        "add": np.hstack([one, S._hats(u_a, S.HATS_1D), S._hats(u_b, S.HATS_1D)]),
        "ten": np.einsum("ni,nj->nij", hats_a, hats_b).reshape(u_win.size, -1),
    }


def _ranks(seed: int, n: int) -> tuple:
    """Three rank vectors in (0, 1) as the test builds them."""
    rng = np.random.default_rng(seed)
    return tuple(S._rank01(rng.standard_normal(n)) for _ in range(3))


def test_sparse_bases_hold_the_dense_values():
    """Every entry of the three sparse design matrices equals the dense one (a few hundred rows, ranks near both ends included)."""
    u_win, u_a, u_b = _ranks(0, 500)
    sparse_bases = _all_bases(u_win, u_a, u_b)
    for name, dense in _dense_bases(u_win, u_a, u_b).items():
        np.testing.assert_allclose(sparse_bases[name].toarray(), dense, rtol=0, atol=2e-6, err_msg=name)


def test_oof_errors_sparse_equal_dense():
    """The out-of-fold errors of the sparse fold Gram path equal those of a dense ridge solved per fold."""
    n = 3000
    u_win, u_a, u_b = _ranks(1, n)
    rng = np.random.default_rng(2)
    y = (np.sin(3 * u_a) * u_b + 0.3 * rng.standard_normal(n)).astype(np.float32)
    folds = rng.permutation(n) % S.FOLDS
    for name, dense in _dense_bases(u_win, u_a, u_b).items():
        absolute, squared = S._oof_errors(_all_bases(u_win, u_a, u_b)[name], y, folds)
        penalty = S.RIDGE * n / dense.shape[1] * np.eye(dense.shape[1])
        reference = np.empty(n)
        for fold in range(S.FOLDS):
            test = folds == fold
            train = ~test
            weights = np.linalg.solve(dense[train].astype(np.float64).T @ dense[train] + penalty, dense[train].astype(np.float64).T @ y[train])
            reference[test] = y[test] - dense[test] @ weights
        np.testing.assert_allclose(absolute, np.abs(reference), rtol=0, atol=5e-4, err_msg=name)
        np.testing.assert_allclose(squared, reference**2, rtol=0, atol=5e-4, err_msg=name)
