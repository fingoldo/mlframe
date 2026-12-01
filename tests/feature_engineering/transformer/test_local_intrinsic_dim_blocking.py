"""local_intrinsic_dim gathers neighbourhoods in row blocks bounded by a byte budget, with the same result as one pass."""

import numpy as np
import polars as pl

from mlframe.feature_engineering.transformer import local_intrinsic_dim as lid


def _run(X: np.ndarray) -> pl.DataFrame:
    """Mode B features of X against itself."""
    return lid.compute_local_intrinsic_dim_features(X, np.zeros(len(X), dtype=np.float32), X, seed=1, k_neighbors=8)


def test_blocked_equals_unblocked_and_uses_several_blocks(monkeypatch) -> None:
    """A one-row budget forces one block per row; the features match the single-pass result."""
    X = np.random.default_rng(2).normal(size=(40, 4)).astype(np.float32)
    whole = _run(X)
    calls = []
    real = lid._block_spectrum_features

    def _spy(neighbor_X, n_features):
        """Record each block's row count and forward."""
        calls.append(neighbor_X.shape[0])
        return real(neighbor_X, n_features)

    monkeypatch.setattr(lid, "_LOCAL_INTRINSIC_DIM_BLOCK_BYTES", 1)
    monkeypatch.setattr(lid, "_block_spectrum_features", _spy)
    blocked = _run(X)
    assert calls == [1] * 40
    np.testing.assert_allclose(blocked.to_numpy(), whole.to_numpy(), rtol=1e-5, atol=1e-6)
