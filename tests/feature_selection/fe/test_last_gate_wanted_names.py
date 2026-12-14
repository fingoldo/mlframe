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
