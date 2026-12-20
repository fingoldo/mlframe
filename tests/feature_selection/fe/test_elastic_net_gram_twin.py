"""The device Gram twin of the lasso / elastic-net pre-selection returns the host coefficients and ranking."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _orthogonal_elastic_net_gram_twin_gpu as twin
from mlframe.feature_selection.filters._orthogonal_elastic_net_ktc import _dev, _host


def _design(n: int, p: int, seed: int = 0) -> "tuple[np.ndarray, np.ndarray]":
    """A design with non-finite values, a constant column and an offset column, and a binary target on two columns."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    X[::53, 0] = np.nan
    X[::97, 2] = np.inf
    X[:, 3] = 2.0
    X[:, 4] += 1e6
    y = (1.5 * X[:, 1] + 0.8 * np.nan_to_num(X[:, 5], posinf=0.0) + rng.standard_normal(n) > 0).astype(np.float64)
    return X, y[:, None]


@pytest.mark.parametrize("l1_ratio", [1.0, 0.5])
@pytest.mark.parametrize("standardize", [True, False])
def test_device_coefficients_match_host(l1_ratio, standardize):
    """|coef| agrees to float32-Gram accuracy and the constant column stays at zero on both sides."""
    X, Y = _design(20_000, 30)
    host = _host(X, Y, 0.01, l1_ratio, standardize)
    dev = _dev(X, Y, 0.01, l1_ratio, standardize)
    assert dev is not None
    np.testing.assert_allclose(dev, host, rtol=1e-3, atol=1e-4)
    assert host[3, 0] == 0.0 and dev[3, 0] == 0.0


def test_ranking_is_the_hosts():
    """The columns are ranked by |coef| in the same order (the quantity the families select on)."""
    X, Y = _design(20_000, 30, seed=1)
    host = _host(X, Y, 0.01, 1.0, True)[:, 0]
    dev = _dev(X, Y, 0.01, 1.0, True)[:, 0]
    top = 6
    assert list(np.argsort(-host)[:top]) == list(np.argsort(-dev)[:top])


def test_multiclass_columns_are_independent_fits():
    """Several target columns give the per-column host fits."""
    X, _ = _design(10_000, 20, seed=2)
    rng = np.random.default_rng(3)
    cls = rng.integers(0, 3, X.shape[0])
    Y = np.stack([(cls == c).astype(np.float64) for c in range(3)], axis=1)
    np.testing.assert_allclose(_dev(X, Y, 0.01, 1.0, True), _host(X, Y, 0.01, 1.0, True), rtol=1e-3, atol=1e-4)


def test_streamed_blocks_equal_the_resident_design(monkeypatch):
    """A design that does not fit as one block is streamed in row blocks and gives the same Gram as the resident one."""
    X, Y = _design(20_000, 16, seed=4)
    whole = twin.standardized_gram(X, Y, standardize=True)
    from mlframe.feature_selection.filters import _device_budget as budget

    real = budget.fit_items
    monkeypatch.setattr(budget, "fit_items", lambda room, _per_item, n_items=None, fixed=0, slack=1.0: min(int(n_items), 3000))
    try:
        streamed = twin.standardized_gram(X, Y, standardize=True)
    finally:
        monkeypatch.setattr(budget, "fit_items", real)
    assert whole is not None and streamed is not None
    np.testing.assert_allclose(streamed[0], whole[0], rtol=1e-5, atol=1e-2)
    np.testing.assert_allclose(streamed[1], whole[1], rtol=1e-5, atol=1e-2)


def test_no_block_fits_returns_none(monkeypatch):
    """A room too small for a block of 1024 rows hands the design back to the host path."""
    X, Y = _design(5_000, 10)
    from mlframe.feature_selection.filters import _device_budget as budget

    monkeypatch.setattr(budget, "fit_items", lambda *a, **k: 1)
    assert twin.standardized_gram(X, Y, standardize=True) is None
