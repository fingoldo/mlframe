"""A SIR direction is kept only when it beats the additive fit of its own source columns."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._sliced_inverse_regression_fe import hybrid_sir_direction_fe


def _frame(n: int, seed: int) -> pd.DataFrame:
    """Five independent uniform columns."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({c: rng.uniform(0.0, 1.0, n) for c in "abcde"})


def test_a_direction_that_restates_an_additive_law_is_rejected():
    """y = a**2 + 0.3*c is a sum of terms of single columns: the blended direction adds nothing over their additive fit, and the rejection is recorded."""
    X = _frame(20000, 1)
    y = (X["a"] ** 2 + 0.3 * X["c"]).to_numpy()
    rejected: list = []
    _aug, winners, _recipes, _enc = hybrid_sir_direction_fe(X, y, reject_sink=lambda **kw: rejected.append(kw))
    assert winners == []
    assert any(r["gate"] == "sir_additive_baseline" for r in rejected)


def test_a_direction_that_no_sum_of_single_column_terms_can_express_is_kept():
    """y = (a + b)**3 - the cross terms of a and b are beyond any additive model of them, the direction beats it."""
    X = _frame(20000, 2)
    y = ((X["a"] + X["b"] - 1.0) ** 3).to_numpy()
    _aug, winners, _recipes, _enc = hybrid_sir_direction_fe(X, y)
    assert winners, "an oblique law of two columns must still yield a SIR direction"
