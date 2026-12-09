"""A lazily recorded pair rejection expands to the row ``record_fe_rejection`` writes for the same arguments, and the cap behaves alike."""

from __future__ import annotations

from types import SimpleNamespace

from mlframe.feature_selection.filters import _fe_rejection_ledger as L


def _eager(est, pair, gate, obs, thr, reason, step, cols):
    """The string-building call the pair screen used."""
    L.record_fe_rejection(est, gate=gate, candidate=str(pair), operands=pair, operator="pair", operand_names="(" + ", ".join(str(cols[i]) for i in pair) + ")", observed=obs, threshold=thr, reason=reason, step=step)


def test_rows_equal_and_cap_is_shared():
    """Same rows for finite and non-finite values; the cap marker appears once, after the same number of records."""
    cols = ["a", "b", "c", "d"]
    for kwargs in ({}, {"fe_rejection_ledger_cap": 3}):
        e1 = SimpleNamespace(_fe_rejection_records_=[], **kwargs)
        e2 = SimpleNamespace(_fe_rejection_records_=[], **kwargs)
        for pair, obs, thr in (((0, 1), 0.2, 0.3), ((1, 2), float("nan"), 0.1), ((2, 3), 0.5, 0.1), ((0, 3), 0.1, 0.1), ((1, 3), 0.0, 0.2)):
            _eager(e1, pair, "order2_maxt_floor", obs, thr, "below_maxt_floor", 2, cols)
            L.record_pair_rejection(e2, pair, "order2_maxt_floor", obs, thr, "below_maxt_floor", 2, cols)
        want = e1._fe_rejection_records_
        got = L.ledger_rows(e2._fe_rejection_records_)
        assert len(got) == len(want)
        for g, w in zip(got, want):
            assert set(g) == set(w)
            for k in w:
                assert (g[k] == w[k]) or (g[k] != g[k] and w[k] != w[k]), k


def test_columnar_frame_equals_the_row_dict_frame():
    """``compute_fe_rejection_ledger`` (columnar) equals the frame of the expanded row dicts, for pair rows mixed with dict rows, with and without ``feature_names_in_``."""
    import numpy as np
    import pandas as pd

    cols = ["a", "b", "c", "d"]
    for names in (None, np.array(cols)):
        est = SimpleNamespace(_fe_rejection_records_=[], feature_names_in_=names)
        L.record_pair_rejection(est, (0, 1), "order2_maxt_floor", 0.2, 0.3, "below_maxt_floor", 1, cols)
        L.record_fe_rejection(est, gate="g", candidate="x", operands=(1, 2), operator="op", observed=0.5, threshold=0.1, reason="r", step=2)
        L.record_pair_rejection(est, (2, 3), "marginal_pair_mi_prescreen", float("nan"), 0.1, "prevalence_ratio", 2, cols)
        want = pd.DataFrame(L.ledger_rows(est._fe_rejection_records_), columns=list(L._LEDGER_COLUMNS))
        L._resolve_index_columns(est, want)
        got = L.compute_fe_rejection_ledger(est)
        pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True), check_dtype=False)


def test_whole_column_frame_equals_the_per_record_frame():
    """A ledger of pair rows only takes the whole-column builder; its frame equals the per-record builder's, with and without ``feature_names_in_`` and with a position past the raw names."""
    import numpy as np
    import pandas as pd

    cols = ["a", "b", "c", "d"]
    rng = np.random.default_rng(0)
    for names, top in ((None, 4), (np.array(cols), 4), (np.array(cols), 7)):
        est = SimpleNamespace(_fe_rejection_records_=[], feature_names_in_=names)
        for a, b in rng.integers(0, top, (60, 2)):
            obs = float(rng.choice([0.1, 0.5, float("nan"), float("inf")]))
            L.record_pair_rejection(est, (int(a), int(b)), "g%d" % (a % 3), obs, 0.2, "r", int(b), cols)
        columns = list(L._LEDGER_COLUMNS)
        fast = L._pair_ledger_frame(est, est._fe_rejection_records_, columns)
        assert fast is not None
        slow = L._ledger_frame(est, est._fe_rejection_records_, columns)
        L._resolve_index_columns(est, slow)
        pd.testing.assert_frame_equal(fast, slow, check_dtype=False)


def test_dict_rows_among_pair_rows_build_the_same_frame():
    """Plain row dicts (the cap marker, other gates) among the pair rows: the whole-column builder gives the per-record builder's frame, with and without ``feature_names_in_``."""
    import numpy as np
    import pandas as pd

    cols = ["a", "b", "c", "d"]
    rng = np.random.default_rng(1)
    for names in (None, np.array(cols)):
        est = SimpleNamespace(_fe_rejection_records_=[], feature_names_in_=names)
        for k, (a, b) in enumerate(rng.integers(0, 4, (40, 2))):
            L.record_pair_rejection(est, (int(a), int(b)), "g", 0.1 * k, 0.2, "r", k, cols)
            if k % 9 == 0:
                est._fe_rejection_records_.append(
                    {"candidate": f"x{k}", "operands": "(1, 7)", "operator": "raw", "gate": "other", "observed": 0.5, "threshold": 0.1, "margin": 0.4, "reason": "z", "step": k, "operand_names": ""}
                )
        columns = list(L._LEDGER_COLUMNS)
        fast = L._pair_ledger_frame(est, est._fe_rejection_records_, columns)
        assert fast is not None
        slow = L._ledger_frame(est, est._fe_rejection_records_, columns)
        L._resolve_index_columns(est, slow)
        pd.testing.assert_frame_equal(fast, slow, check_dtype=False)


def test_a_ledger_without_a_pair_row_takes_the_per_record_builder():
    """No pair row in the ledger: the whole-column builder declines."""
    est = SimpleNamespace(_fe_rejection_records_=[{"candidate": "x"}], feature_names_in_=None)
    assert L._pair_ledger_frame(est, est._fe_rejection_records_, list(L._LEDGER_COLUMNS)) is None


def test_last_gate_by_candidate_equals_the_written_out_rows():
    """The last gate per candidate read from the records equals the one read from the written-out rows."""
    from mlframe.feature_selection.filters._fe_rejection_ledger import PairRejection, last_gate_by_candidate, ledger_rows

    cols = ["a", "b", "c", "d"]
    records = [
        PairRejection((0, 1), "g1", 0.1, 0.2, "r", 1, cols),
        {"gate": "cap", "candidate": "marker"},
        PairRejection((0, 1), "g2", 0.1, 0.2, "r", 2, cols),
        PairRejection((2, 3), "", 0.1, 0.2, "r", 2, cols),
        PairRejection((1, 3), "g3", 0.1, 0.2, "r", 3, cols),
    ]
    want = {}
    for rec in ledger_rows(records):
        if isinstance(rec, dict) and rec.get("gate") and rec.get("candidate") is not None:
            want[str(rec["candidate"])] = str(rec["gate"])
    assert last_gate_by_candidate(records) == want
    assert last_gate_by_candidate(None) == {}


def test_pair_frame_matches_the_per_record_builder_on_odd_values():
    """The column-wise pair frame equals the per-record frame (operand names aside) for NaN, inf, None and text values and for operands past the named columns."""
    import numpy as np
    import pandas as pd

    from mlframe.feature_selection.filters import _fe_rejection_ledger as L

    cols = [f"c{i}" for i in range(50)]

    class _Est:
        """An estimator stand-in carrying only the fitted column names."""

        feature_names_in_ = cols

    vals = [0.1, float("nan"), float("inf"), None, "x", 2.5, -1.0]
    rng = np.random.default_rng(0)
    recs = [L.PairRejection((int(a), int(b)), "g%d" % (a % 3), vals[a % 7], vals[b % 7], "r", int(a % 4), cols) for a, b in rng.integers(0, 60, (400, 2))]
    names = ["candidate", "operands", "operator", "gate", "observed", "threshold", "margin", "reason", "step", "operand_names"]
    fast = L._pair_ledger_frame(_Est(), recs, names)
    ref = L._ledger_frame(_Est(), recs, names)
    assert fast is not None and len(fast) == len(recs)
    keep = [c for c in names if c != "operand_names"]
    pd.testing.assert_frame_equal(fast[keep].reset_index(drop=True), ref[keep].reset_index(drop=True), check_dtype=False)
    assert fast["operand_names"].iloc[0].startswith("(") and "<engineered#" in "".join(fast["operand_names"])
