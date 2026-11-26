"""The usability prepass of ``score_prospective_pairs`` asks only whether an operand has a value of the right length, and asks it once per OPERAND: the 500000 x 1000 fit that spent over half an hour in this loop re-resolved
the two operands of every one of its ~10^5..10^6 pairs, and an engineered operand evicted from the bounded memo was rebuilt each time."""

import numpy as np

from mlframe.feature_selection.filters._mrmr_fe_step import _conditional_maxt, _pair_admission_batch, _pair_gate_batch
from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_rank as R


def _run(monkeypatch, n_ops=30, missing=(), short=()):
    """Run the real prepass over all pairs of ``n_ops`` operands with gates that never pass; returns the operand calls and the pairs that need the usability verdict."""
    n_rows = 50
    pairs = {(i, j): 0.1 for i in range(n_ops) for j in range(i + 1, n_ops)}
    cached_mis = {(i,): 0.05 for i in range(n_ops)} | pairs
    monkeypatch.setattr(_conditional_maxt, "ConditionalPartnerGate", lambda *a, **k: object())
    monkeypatch.setattr(_pair_admission_batch, "batched_asymmetric_relax_verdicts", lambda *a, **k: None)
    monkeypatch.setattr(_pair_gate_batch, "resolve_pair_gates_batch", lambda eligible, *a, **k: [(False, False)] * len(eligible))
    calls: list = []

    def cached_operand(op):
        """The memoised operand value: ``None`` for ``missing``, a wrong-length vector for ``short``."""
        calls.append(op)
        if op in missing:
            return None
        return np.zeros(n_rows - 5 if op in short else n_rows, dtype=np.float32)

    gate_cache, need = R._prepass_gate_and_usability_candidates(
        cached_MIs=cached_mis, checked_pairs=set(), numeric_vars_to_consider=set(range(n_ops)), data=np.zeros((n_rows, n_ops), dtype=np.int8), sort_dict_by_value=None,
        cached_operand=cached_operand, usability_enabled=True, yc_shape_ok=True, gate_kwargs={"self": object(), "classes_y": np.zeros(n_rows, dtype=np.int64)}, sorted_pairs=pairs,
    )
    return calls, need, gate_cache


def test_every_operand_is_resolved_once_whatever_the_number_of_pairs(monkeypatch):
    """30 operands make 435 pairs; the old loop made 870 operand calls, the memo makes 30."""
    calls, need, _ = _run(monkeypatch)
    assert len(calls) == 30 and sorted(set(calls)) == list(range(30))
    assert len(need) == 435


def test_a_pair_with_an_unresolvable_or_short_operand_is_left_out_and_still_costs_one_call_each(monkeypatch):
    """Operand 3 has no value and operand 7 has the wrong length: every pair that holds either is excluded, and each of them was asked once."""
    calls, need, _ = _run(monkeypatch, missing={3}, short={7})
    assert len(calls) == 30
    assert all(3 not in pair and 7 not in pair for pair in need)
    assert len(need) == (28 * 27) // 2
