"""The serial scoring loop skips the candidates whose stored partial gain cannot beat the round's best: the fit selects the same columns with the same gains as when every
candidate is evaluated, and the skip does fire (fewer evaluate_candidate calls)."""

import warnings

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _confirm_predictor_score as CPS


def _frame(seed: int = 0, n: int = 3000, n_noise: int = 40):
    """Four additive signals of decreasing strength and ``n_noise`` noise columns: several greedy rounds over a wide candidate set."""
    rng = np.random.default_rng(seed)
    sig = rng.standard_normal((n, 4))
    cols = {f"s{i}": sig[:, i] for i in range(4)}
    cols.update({f"z{i}": rng.standard_normal(n) for i in range(n_noise)})
    y = (sig @ np.array([1.0, 0.8, 0.6, 0.4]) + 0.3 * rng.standard_normal(n) > 0).astype(np.int64)
    return pd.DataFrame(cols), pd.Series(y, name="y")


def _fit(X, y):
    """A raw-screen fit (no FE), seeded."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    MRMR._FIT_CACHE.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MRMR(verbose=0, fe_max_steps=0, random_state=0).fit(X, y)


def test_skipping_settled_candidates_selects_the_same(monkeypatch):
    """Same names and gains with the skip and with every candidate evaluated, and fewer ``evaluate_candidate`` calls with it."""
    X, y = _frame()
    evaluated: "list[int]" = []
    from mlframe.feature_selection.filters import _confirm_predictor as CP

    real = CP.evaluate_candidate

    def _count(*a, **k):
        """Count the candidates the loop evaluates."""
        evaluated.append(1)
        return real(*a, **k)

    monkeypatch.setattr(CP, "evaluate_candidate", _count)
    with_skip = _fit(X, y)
    n_with = len(evaluated)
    evaluated.clear()
    monkeypatch.setattr(CPS, "settled_gains", lambda ctx, feasible: {})
    without = _fit(X, y)
    assert n_with < len(evaluated), f"the skip never fired: {n_with} evaluations with it, {len(evaluated)} without"
    assert list(with_skip.get_feature_names_out()) == list(without.get_feature_names_out())
    np.testing.assert_array_equal(with_skip.mrmr_gains_, without.mrmr_gains_)
