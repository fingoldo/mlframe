"""The array form of the pre-pass walk (``_step_pairs_prepass_arrays``) makes the per-pair loop's admissions, usage counts and rescue entries, and leaves the sink the same counts and
kept rows, for the bounded-sink screen it serves."""

from __future__ import annotations

import copy
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_pair_rejection_sink as K
from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_main_loop as L
from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_prepass_arrays as A
from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_rank as R
from mlframe.feature_selection.filters._pair_operand_arrays import PairBiasMap


def _case(seed: int, p: int = 40):
    """A pool of singles with zero and positive MI and pairs with every gate outcome, the gate state of every eligible pair, verdicts and Miller-Madow biases."""
    rng = np.random.default_rng(seed)
    cached = {(i,): float(rng.choice([0.0, 0.0, rng.uniform(0.001, 0.05)])) for i in range(p)}
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    rng.shuffle(pairs)
    for pr in pairs:
        cached[tuple(int(v) for v in pr)] = float(rng.uniform(-0.001, 0.08))
    sorted_pairs = dict(sorted(cached.items(), key=lambda kv: -kv[1]))
    keys2 = [k for k in sorted_pairs if len(k) == 2]
    gate = {
        k: (bool(rng.random() < 0.4), bool(rng.random() < 0.5), bool(rng.random() < 0.3), float(rng.uniform(1.0, 1.6)), float(rng.uniform(-0.01, 0.05)))
        for k in keys2
    }
    verdict = {k: bool(rng.random() < 0.3) for k in keys2 if rng.random() < 0.5}
    mm = {tuple(sorted(k)): float(rng.uniform(0, 0.01)) for k in keys2 if rng.random() < 0.5}
    checked = {k for k in keys2 if rng.random() < 0.05}
    numeric = set(range(p)) - {int(rng.integers(p))}
    return sorted_pairs, checked, numeric, cached, mm, gate, verdict


def _prepass(case, with_arrays: bool) -> dict:
    """The pre-pass's walk of ``case``, with or without the gate arrays the batch hands over."""
    sorted_pairs, checked, numeric, cached, _mm, gate, _verdict = case
    elig, pmi, ies, _s0, _s1, pos, zero = R._eligible_pairs(sorted_pairs, cached, checked, numeric, with_zero=True)
    out = {"eligible": elig, "pmi": pmi, "ies": ies, "gates": [gate[p] for p in elig], "pos": pos, "zero": zero}
    if with_arrays:
        out["gate_arrays"] = A._gate_arrays(dict(out))
    return out


def _run(case, *, arrays: bool, rows: int, rescue_all: bool, usability: bool, dense_bias: bool, monkeypatch):
    """Admissions, counts, rescue entries, ledger rows and pair counts of one walk with the sink open; the reference is the loop with the permutation admission asked and refusing."""
    _sorted_pairs, _checked, _numeric, cached, mm, _gate, verdict = copy.deepcopy(case)
    if dense_bias:
        bias = PairBiasMap()
        keys = list(mm)
        bias.fill(np.array([k[0] for k in keys], dtype=np.int64), np.array([k[1] for k in keys], dtype=np.int64), np.array([mm[k] for k in keys]))
        mm = bias
    self = SimpleNamespace(
        _fe_rejection_records_=[],
        fe_rejection_ledger_cap=10_000,
        fe_rejection_ledger_pair_rows=rows,
        fe_prevalence_rescue_all_pairs=rescue_all,
        fe_pair_usability_admission_enable=usability,
        fe_pair_perm_null_admission_enable=not arrays,
    )
    monkeypatch.setattr(L, "_pair_perm_null_admission", lambda *a, **k: False)
    ran: list = []
    real = A.score_pairs_from_prepass_arrays
    monkeypatch.setattr(A, "score_pairs_from_prepass_arrays", lambda *a, **k: ran.append(1) or real(*a, **k))
    counter: Counter = Counter()
    prospective: dict = {}
    failed: dict = {}
    K.open_pair_rejection_sink(self)
    try:
        L._score_pairs_from_prepass(
            self, _prepass(case, arrays), mm, 0.02, verdict, cached, None, None, None, counter, prospective, [f"c{i}" for i in range(40)], 3, failed
        )
    finally:
        K.close_pair_rejection_sink(self)
    assert bool(ran) == arrays
    return (
        list(prospective.items()),
        dict(counter),
        list(failed.items()),
        [tuple(r) for r in self._fe_rejection_records_],
        dict(self._fe_pair_rejection_counts_),
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("rows", [0, 3, 1000])
@pytest.mark.parametrize("rescue_all, usability, dense_bias", [(False, True, False), (True, True, True), (False, False, True)])
def test_array_walk_equals_the_loop(monkeypatch, seed, rows, rescue_all, usability, dense_bias):
    """Every kind of pair (admitted, usability-admitted, each rejection branch, zero-marginal on both sides of the floor): the same results; rows 0 keeps counts only, 3 picks
    the nearest of many, 1000 keeps every row."""
    case = _case(seed)
    ref = _run(case, arrays=False, rows=rows, rescue_all=rescue_all, usability=usability, dense_bias=dense_bias, monkeypatch=monkeypatch)
    got = _run(case, arrays=True, rows=rows, rescue_all=rescue_all, usability=usability, dense_bias=dense_bias, monkeypatch=monkeypatch)
    assert ref[0] and ref[4], "the case must admit and reject pairs"
    assert _prepass(case, False)["zero"], "the case must contain zero-marginal pairs"
    assert got == ref


def test_gate_arrays_from_the_batch_equal_the_tuples():
    """``resolve_pair_gates_batch(arrays_out=)`` hands over the columns of the tuples it returns."""
    from mlframe.feature_selection.filters._mrmr_fe_step._pair_gate_batch import resolve_pair_gates_batch

    rng = np.random.default_rng(7)
    pairs = [(i, j) for i in range(12) for j in range(i + 1, 12)]
    n = len(pairs)
    pmi, ies = rng.uniform(0, 0.05, n).tolist(), rng.uniform(0, 0.05, n).tolist()
    singles = (rng.uniform(0, 0.03, n).tolist(), rng.uniform(0, 0.03, n).tolist())
    arrays: dict = {}
    kw = dict(
        scalar_resolve=None,
        self=None,
        data=None,
        classes_y=None,
        _pair_resident=None,
        _pair_mm_bias={},
        _pair_maxt_floor=0.01,
        _synergy_added_idx=None,
        fe_min_pair_mi_prevalence=1.2,
        _synergy_prev_resolved=1.0,
        _prevalence_debias_auto=False,
        col_codes_cache={},
        conditional_gate=None,
        relax_verdicts=None,
    )
    tuples = resolve_pair_gates_batch(pairs, pmi, ies, singles, arrays_out=arrays, **kw)
    cols = arrays["gate_arrays"]
    assert [tuple(c[i].item() for c in cols) for i in range(n)] == tuples
