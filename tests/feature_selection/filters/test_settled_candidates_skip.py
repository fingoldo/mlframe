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


def _ctx(algo: str, mis: dict, partial: dict):
    """A scoring context with one selected column, the complex mode and the given caches."""
    from types import SimpleNamespace

    return SimpleNamespace(
        partial_gains=partial, cached_MIs=mis, selected_vars=[0], use_simple_mode=False, cached_confident_MIs={}, mrmr_relevance_algo=algo,
    )


def test_zero_relevance_candidates_settle_under_fleuret():
    """Under the fleuret relevance a zero (or NaN) cached relevance goes to the conditional step like a positive one, so its stored gain settles it; under
    another relevance only a positive one does, and a candidate with no stored gain or no cached relevance never settles."""
    feasible = [(1, (1,), 0), (2, (2,), 0), (3, (3,), 0), (4, (4,), 0), (5, (5,), 0)]
    mis = {(1,): 0.2, (2,): 0.0, (3,): float("nan"), (5,): 0.0}
    partial = {1: (0.1, 0), 2: (0.0, 0), 3: (0.05, 0), 4: (0.3, 0)}
    assert CPS.settled_gains(_ctx("fleuret", mis, partial), feasible) == {1: 0.1, 2: 0.0, 3: 0.05}
    assert CPS.settled_gains(_ctx("mrmr", mis, partial), feasible) == {1: 0.1}


def test_settled_skip_drops_the_zero_relevance_calls(monkeypatch):
    """The widened skip evaluates fewer candidates than the positive-relevance one on a fit with noise columns, and selects the same."""
    X, y = _frame(n_noise=60)
    evaluated: "list[int]" = []
    from mlframe.feature_selection.filters import _confirm_predictor as CP

    real = CP.evaluate_candidate

    def _count(*a, **k):
        """Count the candidates the loop evaluates."""
        evaluated.append(1)
        return real(*a, **k)

    monkeypatch.setattr(CP, "evaluate_candidate", _count)
    widened = _fit(X, y)
    n_widened = len(evaluated)
    evaluated.clear()
    real_settled = CPS.settled_gains

    def _positive_only(ctx, feasible):
        """The skip as it was: positive cached relevance only."""
        out = real_settled(ctx, feasible)
        return {k: v for k, v in out.items() if (ctx.cached_MIs.get(next(X for c, X, _ in feasible if c == k)) or 0) > 0}

    monkeypatch.setattr(CPS, "settled_gains", _positive_only)
    positive = _fit(X, y)
    assert n_widened < len(evaluated), f"the widened skip saved nothing: {n_widened} against {len(evaluated)}"
    assert list(widened.get_feature_names_out()) == list(positive.get_feature_names_out())
    np.testing.assert_array_equal(widened.mrmr_gains_, positive.mrmr_gains_)
