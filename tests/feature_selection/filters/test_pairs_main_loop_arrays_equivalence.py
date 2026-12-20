"""The array form of the pair screen's admit/reject loop (kept, not the default: slower in the fit) gives exactly what the per-pair loop gives: admissions in order with their usage counts, rejection records in order (below and past
the ledger cap) and the prevalence-failed rescue entries."""

import copy
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_main_loop as L
from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_rank as R


def _case(seed: int, n_vars: int = 40, n_pairs: int = 600):
    """Random pairs over every branch: zero marginals, missing gate states, each gate outcome, usability verdicts, checked and non-numeric pairs, and a few non-pair keys."""
    rng = np.random.default_rng(seed)
    numeric = set(range(n_vars)) - {3, 7}
    cached = {(v,): float(rng.choice([0.0, rng.uniform(0.001, 0.2)], p=[0.15, 0.85])) for v in range(n_vars)}
    sorted_pairs: dict = {}
    while len(sorted_pairs) < n_pairs:
        a, b = (int(v) for v in rng.integers(0, n_vars, 2))
        if a != b:
            sorted_pairs[(a, b)] = float(rng.choice([0.0, rng.uniform(0.0, 0.3)], p=[0.1, 0.9]))
    for k in range(5):
        sorted_pairs[(k,)] = 0.1
        sorted_pairs[(k, k + 1, k + 2)] = 0.2
    pairs = [p for p in sorted_pairs if len(p) == 2]
    checked = {pairs[i] for i in rng.choice(len(pairs), 20, replace=False)}
    gate = {}
    for p in pairs:
        if rng.random() < 0.03:
            continue  # no pre-pass state: skipped with a warning
        gate[p] = (bool(rng.random() < 0.3), bool(rng.random() < 0.5), bool(rng.random() < 0.4), float(rng.uniform(1.0, 1.5)), float(rng.uniform(-0.05, 0.1)))
    verdict = {p: bool(rng.random() < 0.2) for p in pairs if rng.random() < 0.5}
    mm = {tuple(sorted(p)): float(rng.uniform(0, 0.05)) for p in pairs if rng.random() < 0.5}
    return sorted_pairs, checked, numeric, cached, mm, gate, verdict


def _run(fn, case, cap, rescue_all, usability_on):
    """One run of ``fn`` on a fresh copy of the case; returns everything it wrote."""
    sorted_pairs, checked, numeric, cached, mm, gate, verdict = copy.deepcopy(case)
    self = SimpleNamespace(
        _fe_rejection_records_=[], fe_rejection_ledger_cap=cap, fe_pair_usability_admission_enable=usability_on, fe_pair_perm_null_admission_enable=False,
        fe_synergy_prevalence_rescue_enable=True, fe_prevalence_rescue_all_pairs=rescue_all,
    )
    counter: Counter = Counter()
    prospective: dict = {}
    failed: dict = {}
    fn(self, sorted_pairs, checked, numeric, cached, mm, 0.02, gate, verdict, None, None, None, counter, prospective, [f"c{i}" for i in range(40)], 3, failed)
    return list(prospective.items()), dict(counter), [tuple(r) for r in self._fe_rejection_records_], list(failed.items()), {k: v for k, v in vars(self).items() if k != "_fe_rejection_records_"}


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("cap", [10_000, 50])
@pytest.mark.parametrize("rescue_all,usability_on", [(False, True), (True, False)])
def test_array_loop_equals_the_per_pair_loop(seed, cap, rescue_all, usability_on):
    """Same admissions (order, keys, counts), same records (order, values, the cap marker past the cap) and same rescue entries."""
    case = _case(seed)
    want = _run(R._score_pairs_main_loop, case, cap, rescue_all, usability_on)
    got = _run(R._score_pairs_main_loop_arrays, case, cap, rescue_all, usability_on)
    assert got[0] and got[2], "the case must admit and reject pairs"
    assert got == want


def _route(monkeypatch, *, verbose: int, prepass: bool) -> list:
    """Names of the admit/reject loops ``_score_prospective_pairs_part2`` calls, with every stage before them stubbed (``prepass`` decides whether the pre-pass
    hands back eligible pairs)."""
    from mlframe.feature_selection.filters._mrmr_fe_step import _pair_admission_batch as B

    called: list = []

    def prepass_stage(**kw):
        """The prepass stage stand-in: no gate rows, and an empty zero-marginal list when the prepass runs."""
        if prepass:
            kw["prepass_out"]["zero"] = []
        return {}, []

    monkeypatch.setattr(R, "_pair_gate_resident_enabled", lambda **kw: False)
    monkeypatch.setattr(R, "_maybe_relax_prevalence_for_tail_concentrated_pool", lambda **kw: kw["fe_min_pair_mi_prevalence"])
    monkeypatch.setattr(R, "_prepass_gate_and_usability_candidates", prepass_stage)
    monkeypatch.setattr(B, "batched_perm_null_admissions", lambda *a, **kw: None)
    for name in ("_score_pairs_from_prepass", "_score_pairs_main_loop", "_score_pairs_main_loop_arrays"):
        monkeypatch.setattr(R, name, lambda *a, _n=name, **kw: called.append(_n), raising=False)
    self = SimpleNamespace(fe_pair_usability_admission_enable=False)
    R._score_prospective_pairs_part2(
        np.zeros((4, 2), dtype=np.int32),
        {0, 1},
        lambda d: dict(d),
        {},
        self,
        1,
        verbose,
        0.5,
        None,
        np.zeros(4, dtype=np.int32),
        None,
        None,
        None,
        None,
        False,
        set(),
        None,
        Counter(),
        {},
        ["a", "b"],
        {},
    )
    return called


def test_the_step_calls_the_per_pair_loop(monkeypatch):
    """The scoring step runs the per-pair loop, never the array form (measured slower in the fit, see its docstring)."""
    assert _route(monkeypatch, verbose=0, prepass=False) == ["_score_pairs_main_loop"]


@pytest.mark.parametrize("seed", [0, 3])
def test_array_loop_equals_the_per_pair_loop_with_the_permutation_admission(monkeypatch, seed):
    """With the permutation-null admission on, both loops ask it about the same pairs in the same order and admit the same ones."""
    case = _case(seed)
    asked: list = []

    def fake(self, passes_prevalence, passes_maxt, pair, *a):
        """A deterministic verdict that records the question."""
        asked.append(pair)
        return (pair[0] + pair[1]) % 3 == 0

    monkeypatch.setattr(L, "_pair_perm_null_admission", fake)
    results = []
    for fn in (R._score_pairs_main_loop, R._score_pairs_main_loop_arrays):
        asked.clear()
        sorted_pairs, checked, numeric, cached, mm, gate, verdict = copy.deepcopy(case)
        self = SimpleNamespace(_fe_rejection_records_=[], fe_rejection_ledger_cap=10_000, fe_pair_perm_null_admission_enable=True)
        counter: Counter = Counter()
        prospective: dict = {}
        failed: dict = {}
        fn(self, sorted_pairs, checked, numeric, cached, mm, 0.02, gate, verdict, None, None, None, counter, prospective, [f"c{i}" for i in range(40)], 3, failed)
        results.append((list(asked), list(prospective.items()), dict(counter), [tuple(r) for r in self._fe_rejection_records_], list(failed.items())))
    assert results[0][0], "the case must ask the permutation admission"
    assert results[1] == results[0]


def _prepass_of(case, gate_cache_all):
    """The pre-pass's walk for ``case``: its eligible pairs (with positions and zero-marginal pairs) and the gate state of each from ``gate_cache_all`` (every eligible pair has one, as the pre-pass guarantees)."""
    sorted_pairs, checked, numeric, cached, _mm, _gate, _verdict = case
    elig, pmi, ies, _s0, _s1, pos, zero = R._eligible_pairs(sorted_pairs, cached, checked, numeric, with_zero=True)
    return {"eligible": elig, "pmi": pmi, "ies": ies, "gates": [gate_cache_all[p] for p in elig], "pos": pos, "zero": zero}


@pytest.mark.parametrize("seed", [0, 1, 2, 4])
@pytest.mark.parametrize("cap", [10_000, 50])
@pytest.mark.parametrize("perm_on", [False, True])
def test_prepass_walk_equals_the_per_pair_loop(monkeypatch, seed, cap, perm_on):
    """The loop over the pre-pass's walk makes the same admissions, records, rescue entries and permutation questions as the per-pair loop over the scan."""
    case = _case(seed)
    sorted_pairs, checked, numeric, cached, mm, gate, verdict = case
    rng = np.random.default_rng(100 + seed)
    full_gate = {p: gate.get(p, (bool(rng.random() < 0.3), bool(rng.random() < 0.5), False, 1.2, 0.01)) for p in sorted_pairs if len(p) == 2}  # the pre-pass resolves every eligible pair
    case = (sorted_pairs, checked, numeric, cached, mm, full_gate, verdict)
    asked: list = []

    def fake(self, passes_prevalence, passes_maxt, pair, *a):
        """A deterministic verdict that records the question."""
        asked.append(pair)
        return (pair[0] * 7 + pair[1]) % 4 == 0

    monkeypatch.setattr(L, "_pair_perm_null_admission", fake)
    names = [f"c{i}" for i in range(40)]
    results = []
    for use_walk in (False, True):
        asked.clear()
        sp, ck, nu, ca, m2, g2, v2 = copy.deepcopy(case)
        self = SimpleNamespace(_fe_rejection_records_=[], fe_rejection_ledger_cap=cap, fe_pair_perm_null_admission_enable=perm_on)
        counter: Counter = Counter()
        prospective: dict = {}
        failed: dict = {}
        if use_walk:
            R._score_pairs_from_prepass(self, _prepass_of((sp, ck, nu, ca, m2, g2, v2), g2), m2, 0.02, v2, ca, None, None, None, counter, prospective, names, 3, failed)
        else:
            R._score_pairs_main_loop(self, sp, ck, nu, ca, m2, 0.02, g2, v2, None, None, None, counter, prospective, names, 3, failed)
        results.append((list(asked), list(prospective.items()), dict(counter), [tuple(r) for r in self._fe_rejection_records_], list(failed.items()), {k: v for k, v in vars(self).items() if k != "_fe_rejection_records_"}))
    assert results[0][1] and results[0][3]
    assert _prepass_of(case, full_gate)["zero"], "the case must contain zero-marginal pairs"
    assert results[1] == results[0]


def test_the_step_walks_the_prepass(monkeypatch):
    """The scoring step's fast path is the pre-pass walk when the pre-pass hands back its pairs."""
    assert _route(monkeypatch, verbose=0, prepass=True) == ["_score_pairs_from_prepass"]
