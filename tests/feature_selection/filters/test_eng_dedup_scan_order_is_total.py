"""The strongest-first scan order of the engineered dedup does not depend on emission order, even for a non-transitive preference."""

from __future__ import annotations

import itertools

from mlframe.feature_selection.filters._mrmr_fit_impl._eng_dedup_scan import _strongest_first_order

_MI = {"A": 1.0, "B": 1.5, "C": 2.0}
_MIG = {"A", "C"}


def _prefer(cand: str, kept: str) -> bool:
    """Cross-stage-only preference by MI: same-stage pairs are never preferred, as in the production predicate."""
    if (cand in _MIG) == (kept in _MIG):
        return False
    return _MI[cand] > _MI[kept]


def test_nontransitive_predicate_gives_one_order_for_every_permutation():
    """B beats A, C beats B, A and C tie: every emission order yields the same scan order, strongest first."""
    orders = {tuple(_strongest_first_order(list(p), _prefer)) for p in itertools.permutations(["A", "B", "C"])}
    assert orders == {("C", "B", "A")}


def test_a_predicate_that_never_prefers_keeps_emission_order():
    """With no MI available every column ties and the emission order is kept."""
    assert _strongest_first_order(["x", "y", "z"], lambda a, b: False) == ["x", "y", "z"]
