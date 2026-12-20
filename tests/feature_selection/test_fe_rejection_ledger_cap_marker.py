"""The rejection ledger keeps every record up to its cap, then one ``ledger_capped`` marker, then drops the rest; the raw pair records of the pair screen are capped the same way."""

import types

from mlframe.feature_selection.filters._fe_rejection_ledger import ledger_rows, record_fe_rejection, record_pair_rejection


def test_records_stop_after_the_cap_marker():
    """Below and at the cap every record is kept; the next call appends the marker; later calls add nothing."""
    est = types.SimpleNamespace(fe_rejection_ledger_cap=5, _fe_rejection_records_=None)
    for i in range(5):
        record_fe_rejection(est, gate="g", candidate=f"c{i}")
    assert len(est._fe_rejection_records_) == 5
    record_fe_rejection(est, gate="g", candidate="over")
    assert len(est._fe_rejection_records_) == 6 and est._fe_rejection_records_[-1]["gate"] == "ledger_capped"
    before = list(est._fe_rejection_records_)
    record_fe_rejection(est, gate="g", candidate="dropped")
    assert est._fe_rejection_records_ == before


def test_raw_pair_records_follow_the_same_cap_as_the_plain_records():
    """Twenty pair rejections recorded raw give, once expanded, the rows of recording them through ``record_fe_rejection``: the same kept rows, the same marker, the same drops."""
    cols = ["a", "b", "c", "d"]
    raw = types.SimpleNamespace(fe_rejection_ledger_cap=7, _fe_rejection_records_=[])
    plain = types.SimpleNamespace(fe_rejection_ledger_cap=7, _fe_rejection_records_=[])
    for i in range(20):
        pair = (i % 4, (i + 1) % 4)
        record_pair_rejection(raw, pair, "g", 0.1 * i, 0.5, "low", 1, cols)
        record_fe_rejection(
            plain,
            gate="g",
            candidate=str(pair),
            operands=pair,
            operator="pair",
            operand_names="(" + ", ".join(cols[k] for k in pair) + ")",
            observed=0.1 * i,
            threshold=0.5,
            reason="low",
            step=1,
        )
    assert len(raw._fe_rejection_records_) == 8 and len(plain._fe_rejection_records_) == 8
    got, want = ledger_rows(raw._fe_rejection_records_), ledger_rows(plain._fe_rejection_records_)
    assert [r["gate"] for r in got] == [r["gate"] for r in want]
    assert [r["candidate"] for r in got[:7]] == [r["candidate"] for r in want[:7]]
