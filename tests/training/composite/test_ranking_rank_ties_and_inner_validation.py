"""``_rank01`` tie averaging and ``CompositeRankEstimator`` rejection of inner learners without ``coef_``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier

from mlframe.training.composite.ranking import CompositeRankEstimator, _rank01


def test_rank01_matches_average_rank_with_ties():
    """Tie runs share their mean 0-based rank, identical to scipy's average rank."""
    a = np.array([3.0, 1.0, 3.0, 2.0, 2.0, 2.0, 9.0, 3.0])
    assert np.allclose(_rank01(a), rankdata(a, method="average") - 1.0)


def test_rank01_empty_and_single():
    """Empty and one-element inputs return 0-based ranks without error."""
    assert _rank01(np.array([], dtype=np.float64)).shape == (0,)
    assert _rank01(np.array([5.0])).tolist() == [0.0]


def test_non_linear_pairwise_inner_raises_clear_value_error():
    """A classifier without ``coef_`` on the pairwise path raises ValueError, not AttributeError."""
    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame({"base": rng.normal(size=n), "f": rng.normal(size=n)})
    y = rng.normal(size=n) + X["f"].to_numpy()
    group = np.repeat(np.arange(12), 10)
    est = CompositeRankEstimator(base_column="base", base_estimator=RandomForestClassifier(n_estimators=5, random_state=0))
    with pytest.raises(ValueError, match="coef_"):
        est.fit(X, y, group=group)
