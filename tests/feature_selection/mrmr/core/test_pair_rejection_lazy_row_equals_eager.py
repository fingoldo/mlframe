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
