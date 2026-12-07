"""Identity regression for the _copula_mi_batch y-rank hoist (CPX11).

Hoisting v_full = _rank_to_uniform(y) above the per-column loop must not change
any score vs re-ranking y inside the loop. Covers all-finite y and y/column
NaN masks (which still re-rank the masked subset).
"""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._orthogonal_copula_mi_fe import (
    _bin_mi_uniform_pair,
    _copula_mi_batch,
    _rank_to_uniform,
)


def _reference(X, y, n_bins=20):
    """Helper that reference."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(y, dtype=np.float64).ravel()
    yf = np.isfinite(y)
    out = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        col = X[:, j]
        fin = yf & np.isfinite(col)
        if fin.all():
            u = _rank_to_uniform(col)
            v = _rank_to_uniform(y)  # re-ranked per column (pre-hoist)
        elif fin.sum() >= 2:
            u = _rank_to_uniform(col[fin])
            v = _rank_to_uniform(y[fin])
        else:
            out[j] = 0.0
            continue
        out[j] = _bin_mi_uniform_pair(u, v, n_bins=n_bins)
    return out


@pytest.mark.parametrize("seed", [0, 1, 4])
@pytest.mark.parametrize("with_nan", [False, True])
def test_copula_batch_hoist_identical(seed, with_nan):
    """Copula batch hoist identical."""
    rng = np.random.default_rng(seed)
    n, p = 800, 25
    X = rng.standard_normal((n, p))
    y = rng.standard_normal(n)
    if with_nan:
        X[rng.integers(0, n, 30), rng.integers(0, p, 30)] = np.nan
        y[rng.integers(0, n, 10)] = np.nan
    ref = _reference(X, y)
    got = _copula_mi_batch(X, y)
    # The bias correction subtracts a term of the same size as the plug-in MI of noise, so a last-bit difference in summation order between the two
    # implementations is no longer absorbed by an addition; agreement to 1e-12 is the contract.
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)


def test_columns_sharing_a_nan_pattern_reuse_one_y_rank(monkeypatch):
    """Columns with the same NaN rows rank y once for that pattern and score as the per-column reference."""
    from mlframe.feature_selection.filters import _orthogonal_copula_mi_fe as mod

    rng = np.random.default_rng(3)
    X = rng.standard_normal((3000, 6))
    y = rng.integers(0, 3, 3000).astype(np.float64)
    nan_rows = rng.choice(3000, 300, replace=False)
    X[nan_rows, :4] = np.nan  # four columns share one pattern
    X[nan_rows[:50], 4] = np.nan  # one column has its own
    calls = []
    real = mod._rank_to_uniform
    monkeypatch.setattr(mod, "_rank_to_uniform", lambda a: (calls.append(a.shape[0]), real(a))[1])
    got = _copula_mi_batch(X, y)
    np.testing.assert_allclose(got, _reference(X, y), rtol=0, atol=1e-12)
    assert calls.count(2700) == 4 + 1, calls  # four columns' own ranks plus one y rank for their shared pattern
