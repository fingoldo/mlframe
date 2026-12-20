"""cat_cooccurrence_svd_fit falls back to a sparse truncated SVD above max_cells and agrees with the dense path."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_engineering.cat_cooccurrence_svd import cat_cooccurrence_svd_fit


def _frame(n: int = 4000) -> pd.DataFrame:
    """Two categoricals with a latent shared structure and distinct marginals."""
    rng = np.random.default_rng(0)
    latent = rng.integers(0, 4, n)
    src = latent * 7 + rng.integers(0, 7, n) * (rng.random(n) < 0.7) + rng.integers(0, 28, n) * (rng.random(n) >= 0.7)
    oth = latent * 5 + rng.integers(0, 5, n) * (rng.random(n) < 0.6) + rng.integers(0, 20, n) * (rng.random(n) >= 0.6)
    return pd.DataFrame({"a": src % 28, "b": oth % 20})


@pytest.mark.parametrize("normalize", ["ca", "raw"])
@pytest.mark.parametrize("n_components", [1, 2])
def test_sparse_path_matches_dense(normalize: str, n_components: int) -> None:
    """Forcing the sparse path (tiny max_cells) reproduces the dense embedding."""
    X = _frame()
    dense, _ = cat_cooccurrence_svd_fit(X, "a", "b", n_components=n_components, normalize=normalize)
    sparse, rec = cat_cooccurrence_svd_fit(X, "a", "b", n_components=n_components, normalize=normalize, max_cells=10)
    assert dense.shape == sparse.shape == (len(X), n_components) and rec["n_components"] == n_components
    np.testing.assert_allclose(sparse, dense, atol=1e-5)


def test_huge_cardinality_pair_no_longer_aborts() -> None:
    """Two ID-like columns of 10k levels (1e8 dense cells, above the default cap) now embed through the sparse path."""
    rng = np.random.default_rng(3)
    a = np.r_[np.arange(10_000), np.minimum(rng.zipf(1.5, 30_000), 10_000) - 1]
    b = np.r_[rng.permutation(10_000), np.minimum(rng.zipf(1.5, 30_000), 10_000) - 1]
    X = pd.DataFrame({"a": a, "b": b})
    emb, rec = cat_cooccurrence_svd_fit(X, "a", "b", n_components=1)
    assert emb.shape == (40_000, 1) and np.isfinite(emb).all() and len(rec["lookup"]) == 10_000
