"""The final subsumption pass does not judge a compound built on a raw column none of its judges is built on: no function of the judges carries what that column adds."""

from __future__ import annotations

import numpy as np

import mlframe.feature_selection.filters._fe_retention_subsumption as retention
from mlframe.feature_selection.filters._mrmr_fit_impl._final_subsumption_stage import _standing_compounds

_RAW = frozenset({"a", "b", "c", "g", "k"})
_FIRST = "add(div(sqr(a),exp(b)),add(log(c),(g__sub__b)))"
_SECOND = "add(add(exp(a),invcbrt(k)),add(sin(c),cbrt(g)))"


def _standing(monkeypatch, second: str):
    """``_standing_compounds`` of two compounds when every subsumption verdict says subsumed (the sparse binned CMI that dropped the second compound)."""
    monkeypatch.setattr(retention, "retention_form_is_subsumed", lambda **kwargs: True)
    rng = np.random.default_rng(0)
    values = {_FIRST: rng.standard_normal(200), second: rng.standard_normal(200)}
    multi = [_FIRST, second]
    return _standing_compounds(multi, values, np.zeros(200), None, 0, {}, {}, _RAW)


def test_a_compound_holding_a_raw_no_judge_holds_stays_standing(monkeypatch):
    """The second compound is the only column built on ``k``; before the fix the verdict dropped it and the held-out tree AUC of the output fell from 0.832 to 0.763."""
    assert _SECOND in _standing(monkeypatch, _SECOND)


def test_a_compound_whose_raws_the_judges_hold_is_still_judged(monkeypatch):
    """A compound built only on raws the other compound holds is judged as before (here: dropped by the forced verdict)."""
    covered = "add(exp(a),sin(c))"
    assert covered not in _standing(monkeypatch, covered)
