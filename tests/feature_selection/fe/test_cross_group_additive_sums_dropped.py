"""An additive pair output over two engineered operands from separate signal groups is not emitted: its parts stay as columns of their own (NT_F2 contract)."""

from __future__ import annotations

from types import SimpleNamespace

from mlframe.feature_selection.filters._mrmr_fe_step._step_score_parts import _cross_group_additive_sums


def _recipes():
    """Two pair columns over {c, d} and {a, b}, and one over {a, c} that shares a variable with each."""
    return {
        "(d__ratio_log__c)": SimpleNamespace(src_names=("d", "c")),
        "(a__mul__b)": SimpleNamespace(src_names=("a", "b")),
        "(a__mul__c)": SimpleNamespace(src_names=("a", "c")),
    }


def test_sum_of_two_separate_groups_is_dropped_and_other_forms_stay():
    """add / sub of the {c, d} and {a, b} columns go; mul of the same operands, a sum with a shared variable and a sum of raw columns stay."""
    cols = ["a", "b", "c", "d", "(d__ratio_log__c)", "(a__mul__b)", "(a__mul__c)"]
    additions = {
        (4, 5): (None, None, ["add(prewarp((d__ratio_log__c)),prewarp((a__mul__b)))", "sub((d__ratio_log__c),(a__mul__b))", "mul((d__ratio_log__c),(a__mul__b))"], None, []),
        (5, 6): (None, None, ["add((a__mul__b),(a__mul__c))"], None, []),
        (0, 2): (None, None, ["add(a,c)"], None, []),
    }
    dropped = _cross_group_additive_sums(additions, cols, _recipes())
    assert dropped == {"add(prewarp((d__ratio_log__c)),prewarp((a__mul__b)))", "sub((d__ratio_log__c),(a__mul__b))"}


def test_entries_without_a_pair_key_or_columns_are_ignored():
    """A non-pair key, an empty entry and an index out of range drop nothing."""
    cols = ["(d__ratio_log__c)", "(a__mul__b)"]
    additions = {"polynom": (None, None, ["add(x,y)"], None, []), (0, 1): (None, None, [], None, []), (0, 9): (None, None, ["add(p,q)"], None, [])}
    assert _cross_group_additive_sums(additions, cols, _recipes()) == set()
