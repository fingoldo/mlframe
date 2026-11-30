"""``mdlp_validated`` discretises a wide continuous target into 16 quantile pseudo-classes, like ``mdlp``, not 64 (AUD23-63)."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters._mdlp_validated_split import mdlp_bin_edges_oos_validated, mdlp_bin_edges_validated


def _data(n: int = 3000, seed: int = 0):
    """A column and a continuous target with a step at 0.4, so that a single cut is the right answer."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    return x, np.where(x > 0.4, 1.0, 0.0) + 0.05 * rng.standard_normal(n)


def _discretised(y: np.ndarray, classes: int) -> np.ndarray:
    """The target as quantile class codes, the way the binners do it."""
    return np.searchsorted(np.unique(np.quantile(y, np.linspace(0.0, 1.0, classes + 1)[1:-1])), y, side="right")


def test_oos_validated_default_equals_sixteen_pseudo_classes():
    """A wide continuous target gives the same edges as the same target already cut into 16 quantile classes, and not the edges of 64."""
    x, y = _data()
    default = mdlp_bin_edges_oos_validated(x, y, seed=0)
    assert np.array_equal(default, mdlp_bin_edges_oos_validated(x, _discretised(y, 16), seed=0))
    explicit64 = mdlp_bin_edges_oos_validated(x, y, y_pseudo_classes=64, seed=0)
    assert np.array_equal(explicit64, mdlp_bin_edges_oos_validated(x, _discretised(y, 64), seed=0))


def test_validated_default_equals_sixteen_pseudo_classes():
    """The permutation-validated variant follows the same convention."""
    x, y = _data()
    assert np.array_equal(mdlp_bin_edges_validated(x, y, seed=0), mdlp_bin_edges_validated(x, _discretised(y, 16), seed=0))


def test_a_target_at_or_under_the_cap_is_untouched():
    """A target with at most 64 distinct values is not re-cut by the pseudo-class count."""
    x, y = _data()
    coded = _discretised(y, 40)
    assert np.array_equal(mdlp_bin_edges_oos_validated(x, coded, seed=0), mdlp_bin_edges_oos_validated(x, coded, y_pseudo_classes=4, seed=0))
