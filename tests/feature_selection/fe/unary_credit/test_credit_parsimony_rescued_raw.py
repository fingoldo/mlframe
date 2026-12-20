"""A raw column the residual rescue admitted is judged again by the credit parsimony: it was measured beside the columns of that pass, and once those are gone it must hold its place alone."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._fe_credit_parsimony import _parsimony_design, eliminate


def _owner(rescued: "set[str]", drop_raw: bool = True) -> SimpleNamespace:
    """A fitted-selector stand-in with no engineered recipes, so no raw is a credited source; ``rescued`` plays the raws the residual rescue admitted."""
    return SimpleNamespace(_engineered_recipes_=[], _unary_credit_soft_=set(), _residual_rescue_raws_=set(rescued), fe_drop_redundant_raw_operands=drop_raw)


def _frame(seed: int = 0, n: int = 6000):
    """``y = a + 0.5*b``; ``zn`` is pure noise."""
    rng = np.random.default_rng(seed)
    a, b, zn = (rng.standard_normal(n) for _ in range(3))
    return pd.DataFrame({"a": a, "b": b, "zn": zn}), a + 0.5 * b


def test_a_rescued_raw_is_a_removal_candidate():
    """``zn`` came in through the residual rescue, so it is removable; ``a`` and ``b`` were selected by the greedy pass and are not credited sources, so they stay fixed."""
    X, _ = _frame()
    cols = list(X.columns)
    columns, labels, removable = _parsimony_design(_owner({"zn"}), X, [0, 1, 2], cols)
    assert [lab for lab in labels] == [("raw", "a"), ("raw", "b"), ("raw", "zn")]
    assert removable == [2]
    assert len(columns) == 3


def test_without_the_rescue_record_the_raw_is_not_a_candidate():
    """The same design with no rescued raws has nothing removable: the record is what makes ``zn`` a candidate (before the fix it was never read)."""
    X, _ = _frame()
    _, _, removable = _parsimony_design(_owner(set()), X, [0, 1, 2], list(X.columns))
    assert removable == []


def test_the_raw_toggle_off_keeps_a_rescued_raw():
    """``fe_drop_redundant_raw_operands=False`` keeps every raw column, a rescued one included."""
    X, _ = _frame()
    _, _, removable = _parsimony_design(_owner({"zn"}, drop_raw=False), X, [0, 1, 2], list(X.columns))
    assert removable == []


def test_a_rescued_noise_raw_is_dropped_and_a_rescued_real_raw_stays():
    """End to end over the elimination: rescued noise ``zn`` costs nothing when removed and goes; rescued ``b`` carries a quarter of the signal and stays."""
    X, y = _frame(seed=3)
    columns, labels, removable = _parsimony_design(_owner({"zn", "b"}), X, [0, 1, 2], list(X.columns))
    dropped = {labels[k][1] for k in eliminate(np.column_stack(columns), y, removable, seed=0)}
    assert dropped == {"zn"}
