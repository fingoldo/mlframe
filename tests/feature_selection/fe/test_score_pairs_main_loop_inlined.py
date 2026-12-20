"""The inlined main loop of the pair scoring (``_score_pairs_main_loop``) takes the same decisions, in the same order, as the reference loop over ``_score_prospective_pairs_part1``."""

from __future__ import annotations

import logging
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_rank as R


def _reference(self, sorted_pairs, checked_pairs, numeric_vars, cached_MIs, mm_bias, floor, gate_cache, verdict, counter, prospective, cols, step, rescued):
    """The loop of ``_score_prospective_pairs_part2`` as it reads for ``verbose >= 2``, without its log lines."""
    for raw_vars_pair, pair_mi in sorted_pairs.items():
        if len(raw_vars_pair) != 2 or raw_vars_pair in checked_pairs:
            continue
        if raw_vars_pair[0] in numeric_vars and raw_vars_pair[1] in numeric_vars:
            ind = cached_MIs[(raw_vars_pair[0],)] + cached_MIs[(raw_vars_pair[1],)]
            cmp_ = pair_mi - mm_bias.get(tuple(sorted(raw_vars_pair)), 0.0)
            if ind <= 0:
                if pair_mi > 0 and cmp_ >= floor:
                    prospective[(raw_vars_pair, pair_mi)] = counter[raw_vars_pair[0]] + counter[raw_vars_pair[1]]
                    for var in raw_vars_pair:
                        counter[var] += 1
                else:
                    R._record_pair_rejection(self, raw_vars_pair, "order2_maxt_floor", cmp_, floor, ("xor_zero_marginal_below_maxt" if pair_mi > 0 else "xor_zero_pair_mi"), int(step), cols)
                continue
            gs = gate_cache.get(raw_vars_pair)
            if gs is None:
                continue
            R._score_prospective_pairs_part1(gs, self, raw_vars_pair, cached_MIs, None, None, False, 0, pair_mi, verdict, ind, counter, prospective, cols, step, rescued, floor)


def _pool(seed: int, p: int = 40):
    """A random pool: singles with zero and positive MI, pairs with every gate outcome, a few checked / non-numeric / missing-gate pairs and triples that the loop skips."""
    rng = np.random.default_rng(seed)
    cached = {}
    for i in range(p):
        cached[(i,)] = float(rng.choice([0.0, 0.0, rng.uniform(0.001, 0.05)]))
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    rng.shuffle(pairs)
    for pr in pairs:
        cached[tuple(int(v) for v in pr)] = float(rng.uniform(-0.001, 0.08))
    cached[(0, 1, 2)] = 0.5  # a triple: not a pair, skipped
    sorted_pairs = dict(sorted(cached.items(), key=lambda kv: -kv[1]))
    keys2 = [k for k in sorted_pairs if len(k) == 2]
    gate = {}
    for k in keys2:
        if rng.random() < 0.03:
            continue  # no gate state: skipped with a warning
        gate[k] = (bool(rng.random() < 0.4), bool(rng.random() < 0.5), bool(rng.random() < 0.3), float(rng.uniform(1.0, 1.6)), float(rng.uniform(-0.01, 0.05)))
    verdict = {k: bool(rng.random() < 0.2) for k in keys2 if rng.random() < 0.5}
    mm = {tuple(sorted(k)): float(rng.uniform(0, 0.01)) for k in keys2 if rng.random() < 0.5}
    checked = {k for k in keys2 if rng.random() < 0.05}
    numeric = set(range(p)) - {int(rng.integers(p))}
    return sorted_pairs, checked, numeric, cached, mm, gate, verdict


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("cap", [None, 50])
@pytest.mark.parametrize("rescue_all", [False, True])
def test_inlined_loop_matches_reference(seed, cap, rescue_all, caplog):
    """Admitted pairs, usage counts, rescue routing and rejection records (with the cap marker) are the reference loop's, in its order."""
    sorted_pairs, checked, numeric, cached, mm, gate, verdict = _pool(seed)
    cols = [f"c{i}" for i in range(40)]
    floor = 0.02
    outs = []
    for fast in (False, True):
        self = SimpleNamespace(_fe_rejection_records_=[], fe_rejection_ledger_cap=cap, fe_prevalence_rescue_all_pairs=rescue_all)
        counter: defaultdict = defaultdict(int)
        prospective: dict = {}
        rescued: dict = {}
        with caplog.at_level(logging.WARNING):
            if fast:
                R._score_pairs_main_loop(self, sorted_pairs, checked, numeric, cached, mm, floor, gate, verdict, None, None, False, counter, prospective, cols, 3, rescued)
            else:
                _reference(self, sorted_pairs, checked, numeric, cached, mm, floor, gate, verdict, counter, prospective, cols, 3, rescued)
        outs.append((list(prospective.items()), dict(counter), list(rescued.items()), [tuple(r) if isinstance(r, tuple) else r for r in self._fe_rejection_records_]))
    ref, got = outs
    assert got[0] == ref[0]  # the admitted pairs, their order and usage counts
    assert got[1] == ref[1]
    assert got[2] == ref[2]  # the prevalence-rescue routing
    assert got[3] == ref[3]  # the rejection records, in order, including the cap marker
    assert len(ref[0]) > 0 and len(ref[3]) > 0  # the pool exercises both outcomes


@pytest.mark.parametrize("verbose,want", [(0, ["_score_pairs_main_loop"]), (1, ["_score_pairs_main_loop"]), (2, [])])
def test_part2_routes_to_the_inlined_loop_below_verbose_2(monkeypatch, verbose, want):
    """``_score_prospective_pairs_part2`` hands its loop to ``_score_pairs_main_loop`` when ``verbose < 2``; at ``verbose >= 2`` the reference loop runs itself for its
    log lines (with no pairs, nothing is called)."""
    from collections import Counter

    from mlframe.feature_selection.filters._mrmr_fe_step import _pair_admission_batch as B

    called: list = []
    monkeypatch.setattr(R, "_pair_gate_resident_enabled", lambda **kw: False)
    monkeypatch.setattr(R, "_maybe_relax_prevalence_for_tail_concentrated_pool", lambda **kw: kw["fe_min_pair_mi_prevalence"])
    monkeypatch.setattr(R, "_prepass_gate_and_usability_candidates", lambda **kw: ({}, []))
    monkeypatch.setattr(B, "batched_perm_null_admissions", lambda *a, **kw: None)
    for name in ("_score_pairs_from_prepass", "_score_pairs_main_loop"):
        monkeypatch.setattr(R, name, lambda *a, _n=name, **kw: called.append(_n))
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
    assert called == want
