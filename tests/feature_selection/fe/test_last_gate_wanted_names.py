"""``last_gate_by_candidate`` restricted to the names the provenance looks up gives exactly the entries of the full map for those names, pair rejections included when a wanted name is
the text of a pair."""

from __future__ import annotations

from types import SimpleNamespace

from mlframe.feature_selection.filters._fe_rejection_ledger import last_gate_by_candidate, record_fe_rejection, record_pair_rejection


def _ledger() -> list:
    """Pair rejections (two gates on one pair, the later wins) and plain rows, interleaved."""
    est = SimpleNamespace(_fe_rejection_records_=[], fe_rejection_ledger_cap=None)
    cols = ["a", "b", "c", "d"]
    for i in range(4):
        for j in range(i + 1, 4):
            record_pair_rejection(est, (i, j), "pair_floor", 0.01, 0.02, "below floor", 1, cols)
    record_pair_rejection(est, (0, 1), "pair_ii", 0.0, 0.1, "no synergy", 1, cols)
    record_fe_rejection(est, gate="accuracy_gate", candidate="a__mul__b", operands=(0, 1), operator="mul", operand_names="(a, b)", observed=0.0, threshold=0.015, reason="no uplift", step=1)
    record_fe_rejection(est, gate="redundancy", candidate="a__mul__b", operands=(0, 1), operator="mul", operand_names="(a, b)", observed=0.9, threshold=0.8, reason="dup", step=2)
    record_fe_rejection(est, gate="accuracy_gate", candidate="c__div__d", operands=(2, 3), operator="div", operand_names="(c, d)", observed=0.0, threshold=0.015, reason="no uplift", step=1)
    return est._fe_rejection_records_


def test_the_restricted_map_equals_the_full_map_on_the_wanted_names():
    """Names only, a pair's text, and a name with no rejection: each restricted map holds exactly the full map's entries for its names."""
    records = _ledger()
    full = last_gate_by_candidate(records)
    assert full["(0, 1)"] == "pair_ii" and full["a__mul__b"] == "redundancy" and len(full) == 8
    for wanted in ({"a__mul__b", "zz"}, {"(0, 1)", "c__div__d"}, set()):
        got = last_gate_by_candidate(records, wanted)
        assert got == {k: v for k, v in full.items() if k in wanted}, (wanted, got)


def test_an_engineered_name_in_parentheses_does_not_format_every_pair(monkeypatch):
    """A wanted engineered name that starts with "(" (``(c__add__a)``) next to a pair's text: the map equals the full map's entries, and only the wanted pair is formatted; a wanted
    text that could print a tuple of other values (``('x', 'y')``) still finds its entries."""
    import builtins

    import numpy as np

    from mlframe.feature_selection.filters import _fe_rejection_ledger as led

    est = SimpleNamespace(_fe_rejection_records_=[], fe_rejection_ledger_cap=None)
    cols = [f"c{i}" for i in range(30)]
    for i in range(30):
        for j in range(i + 1, 30):
            record_pair_rejection(est, (i, j), "pair_floor", 0.01, 0.02, "below floor", 1, cols)
    record_pair_rejection(est, (np.int64(3), np.int64(4)), "pair_np", 0.0, 0.1, "numpy positions", 1, cols)
    record_fe_rejection(est, gate="redundancy", candidate="(c__add__a)", operands=(0, 1), operator="add", operand_names="(c, a)", observed=0.9, threshold=0.8, reason="dup", step=2)
    record_fe_rejection(est, gate="odd", candidate="('x', 'y')", operands=(0, 1), operator="pair", operand_names="(x, y)", observed=0.0, threshold=0.1, reason="text pair", step=2)
    records = est._fe_rejection_records_
    full = last_gate_by_candidate(records)
    for wanted in ({"(c__add__a)", "(2, 7)", "zz"}, {"(c__add__a)", "(3, 4)"}, {"('x', 'y')", "(2, 7)"}, {"(c__add__a)"}, {"(5,)", "()"}):
        got = last_gate_by_candidate(records, wanted)
        assert got == {k: v for k, v in full.items() if k in wanted}, (wanted, got)
    formatted: list = []
    monkeypatch.setattr(led, "str", lambda v="": (formatted.append(type(v)), builtins.str(v))[1], raising=False)
    assert last_gate_by_candidate(records, {"(c__add__a)", "(2, 7)"}) == {"(c__add__a)": "redundancy", "(2, 7)": "pair_floor"}
    assert formatted.count(tuple) == 1, "pairs no wanted name can be were formatted"


def test_no_pair_record_is_read_when_no_wanted_text_is_a_tuple(monkeypatch):
    """Wanted names that start with "(" but no printed tuple among them: no pair record can match, so none is formatted, not even one whose pair is not a plain tuple."""
    import builtins

    from mlframe.feature_selection.filters import _fe_rejection_ledger as led

    est = SimpleNamespace(_fe_rejection_records_=[], fe_rejection_ledger_cap=None)
    cols = ["a", "b", "c"]
    record_pair_rejection(est, (0, 1), "pair_floor", 0.01, 0.02, "below floor", 1, cols)
    record_pair_rejection(est, [1, 2], "pair_floor", 0.01, 0.02, "a list pair", 1, cols)
    record_fe_rejection(est, gate="redundancy", candidate="(c__add__a)", operands=(0, 2), operator="add", operand_names="(c, a)", observed=0.9, threshold=0.8, reason="dup", step=2)
    formatted: list = []
    monkeypatch.setattr(led, "str", lambda v="": (formatted.append(type(v)), builtins.str(v))[1], raising=False)
    assert last_gate_by_candidate(est._fe_rejection_records_, {"(c__add__a)", "zz"}) == {"(c__add__a)": "redundancy"}
    assert tuple not in formatted and list not in formatted, formatted
