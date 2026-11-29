"""Cluster 09 regression for 09-F37: dead padding in the denoising autoencoder extractors fails loudly (audit 2026-11-20)."""


def test_bottleneck_width_mismatch_raises_instead_of_padding():
    """09-F37: the unreachable pad/truncate branch is now a loud error."""
    import numpy as np
    import pytest

    from mlframe.feature_engineering.transformer.denoising_autoencoder import _extract_bottleneck

    class _Scaler:
        """Identity scaler."""

        def transform(self, X):
            """Return X unchanged."""
            return X

    class _Dae:
        """MLP stub whose bottleneck is 2 wide."""

        coefs_ = [np.ones((3, 4)), np.ones((4, 2))]
        intercepts_ = [np.zeros(4), np.zeros(2)]

    with pytest.raises(ValueError, match="bottleneck width"):
        _extract_bottleneck(_Dae(), _Scaler(), np.ones((5, 3)), bottleneck_dim=3)
    assert _extract_bottleneck(_Dae(), _Scaler(), np.ones((5, 3)), bottleneck_dim=2).shape == (5, 2)
