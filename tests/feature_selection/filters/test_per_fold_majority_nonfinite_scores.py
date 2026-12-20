"""A failed (non-finite) fold score must veto the majority accept, not count as an ordinary non-improving fold."""

import numpy as np

from mlframe.feature_selection.filters._per_fold_majority_accept import per_fold_majority_accept


def test_nan_fold_blocks_accept():
    """Two of three folds improve, one failed: accept is False and mean_delta is NaN."""
    out = per_fold_majority_accept([0.7, 0.7, 0.7], [0.8, np.nan, 0.9], min_fraction=0.5)
    assert out["accept"] is False
    assert np.isnan(out["mean_delta"])


def test_finite_folds_still_accept():
    """All-finite inputs keep the old majority behaviour."""
    out = per_fold_majority_accept([0.7, 0.7, 0.7], [0.8, 0.6, 0.9], min_fraction=0.5)
    assert out["accept"] is True
