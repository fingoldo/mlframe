"""The cross-group over-materialisation rule covers a binary node only with columns that stay: two artefacts the same pass drops cover nothing."""

from __future__ import annotations

from types import SimpleNamespace

from mlframe.feature_selection.filters._mrmr_fe_step._step_score_parts import _cross_group_overmaterialised_drops


def _drops(columns: dict) -> set:
    """The drops for ``columns`` (name -> operand token set), no gates, no bare gate columns."""
    names = list(columns)
    raw = {nm: frozenset(toks) for nm, toks in columns.items()}
    return _cross_group_overmaterialised_drops(SimpleNamespace(), names, {}, {}, raw, [raw[nm] for nm in names])


def test_true_compound_survives_the_artefacts_that_seem_to_cover_it():
    """{c,d} is "covered" by the artefacts {a,d} and {a,c}; both are dropped (covered by {c,d}, {a,b}, {c,e}), so the compound stays."""
    drops = _drops({"max(abs(a),log(d))": {"a", "d"}, "min(reciproc(a),sign(c))": {"a", "c"}, "mul(log(c),sin(d))": {"c", "d"}, "div(sqr(a),abs(b))": {"a", "b"}, "max(rint(c),neg(e))": {"c", "e"}})
    assert drops == {"max(abs(a),log(d))", "min(reciproc(a),sign(c))"}


def test_node_covered_by_columns_that_stay_is_dropped():
    """A cross-signal node whose operands each sit in a different surviving column is dropped."""
    assert _drops({"f(a,b)": {"a", "b"}, "g(c,d)": {"c", "d"}, "h(a,c)": {"a", "c"}}) >= {"h(a,c)"}


def test_node_covered_by_a_single_column_is_kept():
    """A node inside one other survivor is within-group, not cross-group: kept."""
    assert "x(a,b)" not in _drops({"x(a,b)": {"a", "b"}, "y(a,b,c)": {"a", "b", "c"}})


def test_mutually_covering_nodes_drop_the_weak_artefacts_in_any_order():
    """F2 with_outliers/mdlp, step 0: the true compound {c,d} and the artefacts {a,d}, {a,c} cover each other's operands. The nodes are visited weakest first by the
    marginal MI of the acceptance pass, so the artefacts are dropped and the compound kept whatever order the names arrive in (the compound arrived first and was dropped)."""
    from itertools import permutations

    import numpy as np

    # names that sort with the compound first, so the name tie-break alone would drop it: only the MI order keeps it
    raw = {"k_cd": {"c", "d"}, "x_ad": {"a", "d"}, "y_ac": {"a", "c"}, "z_ab": {"a", "b"}}
    mi = {"k_cd": 1.3346, "x_ad": 1.3117, "y_ac": 0.0729, "z_ab": 0.0585}
    st = SimpleNamespace(_cmi_cands={nm: (np.zeros(3), v) for nm, v in mi.items()})
    for order in permutations(raw):
        toks = {nm: frozenset(raw[nm]) for nm in order}
        drops = _cross_group_overmaterialised_drops(st, list(order), {}, {}, toks, [toks[nm] for nm in order])
        assert drops == {"x_ad", "y_ac"}, order
    toks = {nm: frozenset(raw[nm]) for nm in raw}
    assert "k_cd" in _cross_group_overmaterialised_drops(SimpleNamespace(), list(raw), {}, {}, toks, list(toks.values()))  # without the MI the compound is the one dropped
