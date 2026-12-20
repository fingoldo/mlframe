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
    monkeypatch.setattr(CPS, "settled_stored_at", lambda ctx, feasible: None)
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
        kept = {k: v for k, v in out.items() if (ctx.cached_MIs.get(next(X for c, X, _ in feasible if c == k)) or 0) > 0}
        return np.array([kept.get(c[0], np.nan) for c in feasible]) if kept else None

    monkeypatch.setattr(CPS, "settled_stored_at", _positive_only)
    positive = _fit(X, y)
    assert n_widened < len(evaluated), f"the widened skip saved nothing: {n_widened} against {len(evaluated)}"
    assert list(widened.get_feature_names_out()) == list(positive.get_feature_names_out())
    np.testing.assert_array_equal(widened.mrmr_gains_, positive.mrmr_gains_)


def _walk_reference(feasible, settled, best, gains):
    """The loop the position lists replaced: every position in order, a settled one skipped while its stored gain is at most the best."""
    seen = []
    for cand_idx, _X, _n in feasible:
        stored = settled.get(cand_idx)
        if stored is not None and stored <= best:
            continue
        seen.append(cand_idx)
        if gains[cand_idx] > best:
            best = gains[cand_idx]
    return seen, best


def test_position_lists_visit_what_the_walk_visits(monkeypatch):
    """Over random stored gains (with NaNs and ties) and fresh gains the loop evaluates the same candidates in the same order and ends with the same best."""
    from types import SimpleNamespace

    from mlframe.feature_selection.filters._evaluation_candidate import handle_best_candidate

    rng = np.random.default_rng(0)
    for case in range(200):
        m = int(rng.integers(1, 80))
        feasible = [(i, (i,), 0) for i in range(m)]
        settled = {i: float(rng.choice([0.1, 0.2, 0.3, 0.5, np.nan])) for i in range(m) if rng.random() < 0.7}
        gains = {i: float(rng.choice([0.05, 0.1, 0.2, 0.3, 0.4])) for i in range(m)}
        start = float(rng.choice([-1.0, 0.1, 0.25]))
        monkeypatch.setattr(CPS, "settled_stored_at", lambda ctx, fc, _s=settled: np.array([_s.get(c[0], np.nan) for c in fc]) if _s else None)
        seen: "list[int]" = []

        def _evaluate(cand_idx, _seen=seen, _gains=gains, **_k):
            """The candidate's fresh gain, recorded."""
            _seen.append(cand_idx)
            return _gains[cand_idx], set()

        ctx = SimpleNamespace(
            selected_vars=[0], use_simple_mode=False, cached_MIs={}, cached_cond_MIs={}, entropy_cache=None, y=None, factors_data=np.zeros((2, 2)), factors_nbins=None,
            factors_names=[str(i) for i in range(m)], classes_y=None, classes_y_safe=None, freqs_y=None, use_gpu=True, freqs_y_safe=None, partial_gains={},
            baseline_npermutations=2, mrmr_relevance_algo="fleuret", mrmr_redundancy_algo="fleuret", max_veteranes_interactions_order=1, cached_confident_MIs={},
            max_runtime_mins=None, start_time=None, min_relevance_gain=0.0, verbose=0, ndigits=5, random_seed=0,
        )
        best, _cand, _out = CPS.score_candidates_serial(
            ctx, feasible, start, None, np.zeros(m), None, None, lambda **k: None, _evaluate, handle_best_candidate,
        )
        ref_seen, ref_best = _walk_reference(feasible, settled, start, gains)
        assert seen == ref_seen, f"case {case}"
        assert best == ref_best


def _reference_stored_at(ctx, feasible):
    """The array the loop built from the dictionary form: each position's settled gain, NaN where none, ``None`` when nothing settles."""
    settled = CPS.settled_gains(ctx, feasible)
    return np.array([settled.get(c[0], np.nan) for c in feasible]) if settled else None


def test_the_array_form_is_the_dictionary_forms():
    """``settled_stored_at`` gives the array built from ``settled_gains`` over random caches: NaN, zero and negative relevances, missing ones, confident ones and
    candidates without a stored gain, under the fleuret relevance and another one."""
    from types import SimpleNamespace

    rng = np.random.default_rng(5)
    for case in range(300):
        m = int(rng.integers(1, 60))
        feasible = [(i, (i,) if rng.random() < 0.8 else (i, i + 1), 0) for i in range(m)]
        mis = {X: float(rng.choice([0.2, 0.0, -0.1, np.nan])) for _c, X, _n in feasible if rng.random() < 0.8}
        partial = {c: (float(rng.choice([0.1, 0.0, 0.3, np.nan])), 0) for c, _X, _n in feasible if rng.random() < 0.8}
        confident = {X: 1.0 for _c, X, _n in feasible if rng.random() < 0.15}
        for algo in ("fleuret", "mrmr"):
            ctx = SimpleNamespace(partial_gains=partial, cached_MIs=mis, selected_vars=[0], use_simple_mode=False, cached_confident_MIs=confident, mrmr_relevance_algo=algo)
            got, ref = CPS.settled_stored_at(ctx, feasible), _reference_stored_at(ctx, feasible)
            assert (got is None) == (ref is None), f"case {case} {algo}"
            if ref is not None:
                np.testing.assert_array_equal(got, ref, err_msg=f"case {case} {algo}")


def test_the_array_form_falls_back_on_a_cached_value_that_is_no_number():
    """A stored partial gain that is no number sends the array form to the dictionary form, with the same answer."""
    from types import SimpleNamespace

    feasible = [(1, (1,), 0), (2, (2,), 0)]
    ctx = SimpleNamespace(partial_gains={1: (None, 0), 2: (0.1, 0)}, cached_MIs={(1,): 0.2, (2,): 0.3}, selected_vars=[0], use_simple_mode=False, cached_confident_MIs={},
                          mrmr_relevance_algo="mrmr")
    got = CPS.settled_stored_at(ctx, feasible)
    assert got[1] == 0.1 and got[0] is not None
