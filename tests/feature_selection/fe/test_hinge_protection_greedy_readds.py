"""The hinge protection re-adds legs greedily: each further leg must lift the held-out fit over the selected set plus the legs already re-added."""

import numpy as np

from mlframe.feature_selection.filters._mrmr_fit_impl._friend_graph_and_redundancy._group2 import _greedy_hinge_readds
from mlframe.feature_selection.filters._mrmr_fit_impl._friend_graph_and_redundancy._heldout_gate import build_heldout_incr_probe


class _Est:
    """The two attributes the probe builder reads from the estimator."""

    random_seed = 0
    cv_policy = None


def _relu_lt(x, k):
    """``max(0, k - x)``."""
    return np.maximum(0.0, k - x)


def _readds(legs, y, base):
    """The indices the greedy pass re-adds over the selected design ``base``."""
    est = _Est()
    probe = build_heldout_incr_probe(y_gate=y, sel_value_cols=base, random_seed=0, cv_policy=None)
    return _greedy_hinge_readds(legs, probe, base, y, est, 0.003)


def test_two_legs_of_one_kink_readd_one():
    """Two legs at nearby knots of a single kink: each lifts the selected set alone, but the second adds nothing over the first."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 4.0, 4000)
    y = 2.0 * _relu_lt(x, 2.6) + 0.3 * rng.normal(size=4000)
    base = [rng.normal(size=4000)]  # an unrelated selected column
    legs = [(10, _relu_lt(x, 2.6), None), (11, _relu_lt(x, 2.5), None)]
    assert len(_readds(legs, y, base)) == 1


def test_two_distinct_kinks_readd_both():
    """Two kinks at far-apart knots, each with its own slope change: the second still lifts the fit over the first, so both come back."""
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 4.0, 4000)
    y = 2.0 * _relu_lt(x, 1.0) + 2.0 * np.maximum(0.0, x - 3.0) + 0.3 * rng.normal(size=4000)
    base = [rng.normal(size=4000)]
    legs = [(20, _relu_lt(x, 1.0), None), (21, np.maximum(0.0, x - 3.0), None)]
    assert sorted(_readds(legs, y, base)) == [20, 21]


def test_a_leg_below_the_floor_is_not_readded():
    """A leg of a source unrelated to the target adds nothing and stays out."""
    rng = np.random.default_rng(2)
    x = rng.uniform(0.0, 4.0, 4000)
    y = rng.normal(size=4000)
    assert _readds([(30, _relu_lt(x, 2.0), None)], y, [rng.normal(size=4000)]) == []
