"""The exact MI uses the entropy of the bin-mean probability, so it depends on the column (audit 2026-11-30, finding 02-F1)."""

import numpy as np

from mlframe.data.datasets._oracle import _exact_mi_independent


def test_mixed_probabilities_with_equal_bin_means_give_zero_mi():
    """E[p | x] is 0.5 in both bins (0.1/0.9 and 0.5/0.5), so the column carries no information: I = 0."""
    column = np.array([0.0, 0.0, 1.0, 1.0])
    true_prob = np.array([0.1, 0.9, 0.5, 0.5])
    got = _exact_mi_independent(column, true_prob, n_bins=2)
    assert got is not None
    np.testing.assert_allclose(got, 0.0, atol=1e-12)
