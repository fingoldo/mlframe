"""Which output columns the credit parsimony may remove: a credited form is protected only while it is the one form of its source, and a raw column the credit gave a
form this fit stays a candidate after that form was pruned."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

import mlframe.feature_selection.filters._fe_retention_subsumption as retention
from mlframe.feature_selection.filters._fe_credit_parsimony import _parsimony_design


def _design(monkeypatch, recipes, form_objs, raws):
    """The removable labels of ``_parsimony_design`` on a small frame, every recipe replayed as a column of ones plus noise."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({c: rng.standard_normal(50) for c in ("x4", "c1", "c4")})
    monkeypatch.setattr(retention, "replay_candidate_host", lambda recipe, X, apply_fn: rng.standard_normal(len(X)))
    owner = SimpleNamespace(_engineered_recipes_=recipes, _unary_credit_soft_=set(), _unary_credit_form_objs_=form_objs, fe_drop_redundant_raw_operands=True)
    cols = list(X.columns)
    _columns, labels, removable = _parsimony_design(owner, X, [cols.index(r) for r in raws], cols)
    return {labels[j][1] for j in removable}


def _credit(name, src):
    """A unary-credit recipe stub."""
    return SimpleNamespace(kind="unary_credit", name=name, src_names=[src])


def test_two_credited_forms_of_one_source_are_both_removable(monkeypatch):
    """cbrt(c4) and sin(c4) came from two credit calls of one fit; before the fix both were protected and stayed beside x4 in the output."""
    removable = _design(monkeypatch, [_credit("cbrt(c4)", "c4"), _credit("sin(c4)", "c4")], {"c4": object()}, ["x4", "c4"])
    assert {"cbrt(c4)", "sin(c4)"} <= removable


def test_the_one_credited_form_of_a_source_stays_protected(monkeypatch):
    """A single credited form is the exact form the pass protects."""
    removable = _design(monkeypatch, [_credit("sin(c4)", "c4")], {"c4": object()}, ["x4", "c4"])
    assert "sin(c4)" not in removable
    assert "c4" in removable


def test_a_raw_whose_credited_form_was_pruned_is_a_candidate(monkeypatch):
    """rankgauss(c1) was credited then pruned by the residual rescue; before the fix the raw c1 was protected and stayed in the output."""
    removable = _design(monkeypatch, [], {"c1": object()}, ["x4", "c1"])
    assert "c1" in removable
    assert "x4" not in removable
