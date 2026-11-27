"""The auto-escalation does not propose richer bases for a pair whose two operands are monotone copies of one signal."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._fe_auto_escalation import _drop_duplicate_operand_pairs


def _entry(i, j, names):
    """One eligible-pair entry as ``_select_eligible_pairs`` returns it."""
    return ((i, j), 0.5, names[i], names[j])


def test_anticorrelated_and_monotone_copies_are_dropped_independent_pairs_stay():
    """-x + small noise and a monotone map of x are dropped; an unrelated column keeps its pair."""
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.standard_normal(n)
    X = pd.DataFrame({"x": x, "neg": -x + 0.05 * rng.standard_normal(n), "exp": np.exp(x), "other": rng.standard_normal(n)})
    names = list(X.columns)
    info: dict = {}
    eligible = [_entry(0, 1, names), _entry(0, 2, names), _entry(0, 3, names)]
    kept = _drop_duplicate_operand_pairs(eligible, X, None, info)
    assert [(e[2], e[3]) for e in kept] == [("x", "other")]
    assert info["skipped_duplicate_operand_pairs"] == [("x", "neg"), ("x", "exp")]
    assert info["eligible_pairs"] == [("x", "other")]


def test_no_duplicates_leaves_the_list_and_info_untouched():
    """Without a duplicate pair nothing is recorded."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.standard_normal(500), "b": rng.standard_normal(500)})
    info: dict = {}
    eligible = [_entry(0, 1, list(X.columns))]
    assert _drop_duplicate_operand_pairs(eligible, X, None, info) == eligible
    assert info == {}
