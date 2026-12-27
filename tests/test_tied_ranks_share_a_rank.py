"""Tied values rank alike: position must not decide what a rank correlation or a rank fusion sees."""

import numpy as np

from mlframe.feature_selection.filters._fe_interaction_prerank import _rank_desc
from mlframe.feature_selection.filters._fe_usability_signal import _rank_transform
from mlframe.reporting.charts.engineered_separability import _rank


def test_an_all_tied_ingredient_prefers_no_column():
    """A failed gradient-boosting ingredient is all zeros: it must not rank the first columns best."""
    assert _rank_desc(np.zeros(5)).tolist() == [2.0] * 5
    assert _rank_desc(np.array([1.0, np.nan, 3.0])).tolist() == [1.0, 2.0, 0.0]


def test_a_tied_target_gets_tied_ranks():
    """A binary target ranked by position would correlate with the order of its rows."""
    y = np.array([1.0, 0.0, 1.0, 0.0])
    assert np.asarray(_rank_transform(y)).tolist() == [2.5, 0.5, 2.5, 0.5]
    assert _rank(y).tolist() == [2.5 / 3, 0.5 / 3, 2.5 / 3, 0.5 / 3]
