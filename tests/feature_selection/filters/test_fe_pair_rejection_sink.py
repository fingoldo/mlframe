"""The pair screen's rejection sink: counts per (gate, reason, step) and the nearest misses of each group, the same as a brute-force pass over the full ledger the screen writes without it."""

from __future__ import annotations

import copy
import math
import warnings
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _fe_pair_rejection_sink as S
from mlframe.feature_selection.filters._fe_rejection_ledger import PairRejection, compute_fe_rejection_ledger, record_pair_rejection
from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_rank as R


def _gap(r) -> float:
    """The sink's ranking key of one record, computed the plain way."""
    o, t = float(r[2]), float(r[3])
    g = abs(o - t) / max(abs(t), np.finfo(np.float64).tiny)
    return g if math.isfinite(g) else math.inf


def _brute(full: list, rows: int) -> "tuple[dict, list]":
    """``(counts, listed rows in screen order)`` of the full record list."""
    groups: dict = defaultdict(list)
    for pos, r in enumerate(full):
        groups[(r[1], r[4], r[5])].append((_gap(r), pos, r))
    listed = sorted((it for g in groups.values() for it in sorted(g, key=lambda t: (t[0], t[1]))[:rows]), key=lambda t: t[1])
    return {k: len(v) for k, v in groups.items()}, [r for _g, _p, r in listed]


def _records(seed: int, n: int) -> list:
    """``n`` pair rejections over three gates and several steps, with ties, NaNs and a zero threshold."""
    rng = np.random.default_rng(seed)
    names = tuple(f"c{i}" for i in range(50))
    gates = [
        ("order2_maxt_floor", "below_maxt_floor"),
        ("marginal_pair_mi_prescreen", "prevalence_ratio"),
        ("pair_partner_test", "weaker_operand_not_standing_out"),
    ]
    out = []
    for _ in range(n):
        g, r = gates[int(rng.integers(3))]
        obs = float(np.round(rng.uniform(0, 0.05), 3))  # rounded: equal gaps occur
        thr = float(rng.choice([0.02, 0.03, 0.0]))
        if rng.random() < 0.05:
            obs = float("nan")
        a, b = sorted(int(v) for v in rng.choice(50, 2, replace=False))
        out.append(PairRejection((a, b), g, obs, thr, r, int(rng.integers(2)), names))
    return out


@pytest.mark.parametrize("rows", [0, 1, 7, 100000])
@pytest.mark.parametrize("chunk", [5, 64, 100000])
def test_counts_and_nearest_rows_equal_a_brute_force_pass(rows, chunk):
    """Over chunk boundaries, ties and NaN gaps: every group's count, and its ``rows`` nearest misses (the earlier pair first on a tie) listed in screen order."""
    full = _records(0, 900)
    sink = S.PairRejectionSink(rows, chunk=chunk)
    for i, r in enumerate(full):
        sink.add(r) if i % 3 else sink.extend([r])
    counts, listed = _brute(full, rows)
    got = sink.listed()
    assert sink.counts == counts
    assert [id(r) for r in got] == [id(r) for r in listed]


def _est(rows):
    """A stand-in estimator with an empty ledger."""
    return SimpleNamespace(_fe_rejection_records_=[], fe_rejection_ledger_cap=None, fe_rejection_ledger_pair_rows=rows)


def test_close_writes_the_listed_rows_one_marker_per_cut_group_and_adds_the_counts():
    """The listed rows go into the ledger, a group with pairs not listed gets one ``pair_rejections_unlisted`` row with the numbers, the counts add up over two screens, and once the
    sink is closed ``record_pair_rejection`` writes to the ledger again."""
    full = _records(1, 400)
    est = _est(3)
    assert S.open_pair_rejection_sink(est) is not None
    for r in full:
        record_pair_rejection(est, *r)
    assert est._fe_rejection_records_ == []  # every rejection went to the sink
    S.close_pair_rejection_sink(est)
    counts, listed = _brute(full, 3)
    recs = est._fe_rejection_records_
    pairs = [r for r in recs if type(r) is PairRejection]
    markers = [r for r in recs if isinstance(r, dict)]
    assert pairs == listed
    assert len(markers) == sum(1 for n in counts.values() if n > 3)
    for m in markers:
        assert m["gate"] == "pair_rejections_unlisted" and m["observed"] + 3 == m["threshold"]
    assert est._fe_pair_rejection_counts_ == {k: (n, min(n, 3)) for k, n in counts.items()}
    S.open_pair_rejection_sink(est)
    record_pair_rejection(est, *full[0])
    S.close_pair_rejection_sink(est)
    key = (full[0][1], full[0][4], full[0][5])
    assert est._fe_pair_rejection_counts_[key] == (counts[key] + 1, min(counts[key], 3) + 1)
    n = len(est._fe_rejection_records_)
    record_pair_rejection(est, *full[0])
    assert len(est._fe_rejection_records_) == n + 1 and not hasattr(est, S.SINK_ATTR)
    frame = S.pair_rejection_counts_frame(est._fe_pair_rejection_counts_)
    assert list(frame.columns) == ["gate", "reason", "step", "rejected", "listed"] and frame["rejected"].sum() == len(full) + 1


def test_every_pair_listed_opens_no_sink():
    """``fe_rejection_ledger_pair_rows=None``: no sink, the screen writes every pair as before."""
    est = _est(None)
    assert S.open_pair_rejection_sink(est) is None
    record_pair_rejection(est, (0, 1), "order2_maxt_floor", 0.1, 0.2, "below_maxt_floor", 0, ("a", "b"))
    S.close_pair_rejection_sink(est)
    assert len(est._fe_rejection_records_) == 1 and not hasattr(est, S.COUNTS_ATTR)


def _pool(seed: int, p: int = 30):
    """Singles with zero and positive MI and pairs with every gate outcome, as the pair screen sees them."""
    rng = np.random.default_rng(seed)
    cached = {(i,): float(rng.choice([0.0, rng.uniform(0.001, 0.05)])) for i in range(p)}
    for i in range(p):
        for j in range(i + 1, p):
            cached[(i, j)] = float(rng.uniform(-0.001, 0.08))
    sorted_pairs = dict(sorted(cached.items(), key=lambda kv: -kv[1]))
    keys2 = [k for k in sorted_pairs if len(k) == 2]
    gate = {
        k: (bool(rng.random() < 0.3), bool(rng.random() < 0.5), bool(rng.random() < 0.3), float(rng.uniform(1.0, 1.6)), float(rng.uniform(-0.01, 0.05)))
        for k in keys2
    }
    return sorted_pairs, cached, gate


@pytest.mark.parametrize("form", ["inlined", "arrays"])
def test_the_pair_loops_write_into_the_open_sink(form):
    """The inlined loop's recorder and the array form's writer feed the open sink: the ledger afterwards is the nearest misses of the ledger the same loop writes without it."""
    sorted_pairs, cached, gate = _pool(3)
    cols = [f"c{i}" for i in range(30)]
    out = {}
    for rows in (None, 4):
        est = SimpleNamespace(
            _fe_rejection_records_=[],
            fe_rejection_ledger_cap=None,
            fe_rejection_ledger_pair_rows=rows,
            fe_pair_usability_admission_enable=False,
            fe_pair_perm_null_admission_enable=False,
        )
        sink = S.open_pair_rejection_sink(est)
        loop = R._score_pairs_main_loop if form == "inlined" else R._score_pairs_main_loop_arrays
        loop(est, sorted_pairs, set(), set(range(30)), cached, {}, 0.02, gate, {}, None, None, False, defaultdict(int), {}, cols, 2, {})
        if sink is not None:
            assert (
                est._fe_rejection_records_ == [] and len(sink.chunk) + sum(sink.counts.values()) > 0
            )  # the sink took the rejections (held, or counted on a merge)
        S.close_pair_rejection_sink(est)
        out[rows] = est
    full = out[None]._fe_rejection_records_
    assert len(full) > 100
    counts, listed = _brute(full, 4)
    got = [r for r in out[4]._fe_rejection_records_ if type(r) is PairRejection]
    assert [tuple(r) for r in got] == [tuple(r) for r in listed]
    assert {k: v[0] for k, v in out[4]._fe_pair_rejection_counts_.items()} == counts
    assert Counter(r["gate"] for r in out[4]._fe_rejection_records_ if isinstance(r, dict)) == {
        "pair_rejections_unlisted": sum(1 for n in counts.values() if n > 4)
    }
    led = compute_fe_rejection_ledger(SimpleNamespace(feature_names_in_=None), out[4]._fe_rejection_records_)
    assert len(led) == len(out[4]._fe_rejection_records_)


def test_a_fit_lists_the_nearest_pairs_and_counts_them_all():
    """A fit whose pair screen rejects pairs: with two rows a group the ledger lists at most two pairs per gate, reason and step, the counts equal the rows of the fit that lists every
    pair, and the selection is the same."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    rng = np.random.default_rng(1)
    n = 1200
    X = pd.DataFrame(rng.standard_normal((n, 8)), columns=[f"x{j}" for j in range(8)])
    y = pd.Series(((X["x0"] * X["x1"] + 0.3 * X["x2"]) > 0).astype(np.int64))
    fits = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for rows in (None, 2):
            MRMR._FIT_CACHE.clear()
            fits[rows] = MRMR(verbose=0, random_seed=0, fe_max_steps=1, fe_rejection_ledger_pair_rows=rows).fit(X, y)
    full, cut = fits[None].fe_rejection_ledger_, fits[2].fe_rejection_ledger_
    full_pairs = full[full["operator"] == "pair"]
    assert len(full_pairs) > 2, "the fit should reject some pairs"
    want = full_pairs.groupby(["gate", "reason", "step"]).size()
    counts = fits[2].fe_pair_rejection_counts_.set_index(["gate", "reason", "step"])
    assert counts["rejected"].sort_index().to_dict() == want.sort_index().to_dict()
    cut_pairs = cut[(cut["operator"] == "pair") & (cut["gate"] != "pair_rejections_unlisted")]
    assert cut_pairs.groupby(["gate", "reason", "step"]).size().max() <= 2
    assert (cut["gate"] == "pair_rejections_unlisted").any(), "some group should have more than two rejected pairs"
    assert set(cut_pairs["candidate"]) <= set(full_pairs["candidate"])
    assert list(fits[2].get_feature_names_out()) == list(fits[None].get_feature_names_out())
    assert fits[None].fe_pair_rejection_counts_.empty
    assert copy.deepcopy(fits[2]).fe_pair_rejection_counts_.equals(fits[2].fe_pair_rejection_counts_)


def test_listed_rows_past_the_ledger_cap_leave_the_cap_marker_and_keep_the_counts():
    """The listed rows enter the ledger under its cap: past it the cap marker is written once and the rest dropped, while the counts still hold every rejected pair."""
    full = _records(2, 60)
    est = _est(1000)
    est.fe_rejection_ledger_cap = 4
    S.open_pair_rejection_sink(est)
    for r in full:
        record_pair_rejection(est, *r)
    S.close_pair_rejection_sink(est)
    recs = est._fe_rejection_records_
    assert [type(r) for r in recs[:4]] == [PairRejection] * 4 and recs[4]["gate"] == "ledger_capped" and len(recs) == 5
    assert sum(n for n, _k in est._fe_pair_rejection_counts_.values()) == len(full)
