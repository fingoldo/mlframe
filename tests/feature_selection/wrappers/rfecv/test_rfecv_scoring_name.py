"""RFECV accepts a scoring NAME: the folds call the scorer directly, so a string has to be resolved to sklearn's scorer first."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from mlframe.feature_selection.wrappers import RFECV


def test_a_scoring_name_is_resolved_and_the_signal_is_selected():
    """``scoring="accuracy"`` used to reach the fold scorer as a bare string and raise ``'str' object is not callable`` on the first fold."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 5)), columns=list("abcde"))
    y = (X["a"] > 0).astype(int)
    sel = RFECV(estimator=LogisticRegression(), scoring="accuracy", verbose=0).fit(X, y)
    assert callable(sel.scoring_)
    assert "a" in list(X.columns[np.asarray(sel.support_, dtype=bool)])
