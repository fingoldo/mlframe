"""prune_holdout_fraction scores the keep/drop choice of whole methods on rows the methods were not fit on."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_engineering import multi_decomposition_bank as mdb


def _data(n: int = 400) -> tuple:
    """Eight features, label driven by the leading direction."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 8))
    X[:, 0] *= 4.0
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(8)]), (X[:, 0] + rng.normal(size=n) > 0).astype(int)


def test_holdout_prune_scores_methods_on_unfitted_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The screening fit sees only the non-held-out rows; the final bank is refit on all rows with the surviving methods."""
    df, y = _data()
    fit_sizes: list = []
    real = mdb.fit_multi_decomposition_bank

    def _spy(frame, *args, **kwargs):
        """Record each fit's row count and forward."""
        fit_sizes.append(len(frame))
        return real(frame, *args, **kwargs)

    monkeypatch.setattr(mdb, "fit_multi_decomposition_bank", _spy)
    bank, fitted = mdb.fit_multi_decomposition_bank(
        df, n_components=3, methods=("svd", "pca", "srp"), y=y, prune_uninformative_methods=True, prune_holdout_fraction=0.25, prune_tolerance=0.02
    )
    assert fit_sizes == [400, 300]
    assert len(bank) == 400 and list(bank.columns) == fitted.keep_cols and fitted.keep_cols
    assert any(c.startswith("decomp_pca_") for c in bank.columns)


def test_holdout_fraction_validated() -> None:
    """A fraction outside [0, 1) is rejected."""
    df, y = _data()
    with pytest.raises(ValueError, match="prune_holdout_fraction"):
        mdb.fit_multi_decomposition_bank(df, y=y, prune_uninformative_methods=True, prune_holdout_fraction=1.0)
