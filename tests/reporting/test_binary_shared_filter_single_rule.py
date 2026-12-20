"""Both the binary-chart filter and the decision-curve filter apply one shared masking rule."""

import logging

import numpy as np

from mlframe.reporting.charts import decision_curve as dc
from mlframe.reporting.charts._binary_shared import _finite_binary, _finite_binary_filter


def test_filter_reports_dropped_count_and_bad_labels() -> None:
    """The shared filter returns the kept pairs, the total dropped and the off-{0,1} labels."""
    y = np.array([0, 1, 2, 1, 0, 1], dtype=float)
    s = np.array([0.1, 0.9, 0.5, np.nan, 0.2, 0.8])
    yt, ys, dropped, bad = _finite_binary_filter(y, s)
    assert yt.tolist() == [0, 1, 0, 1]
    assert ys.tolist() == [0.1, 0.9, 0.2, 0.8]
    assert dropped == 2
    assert bad.tolist() == [2.0]


def test_decision_curve_filter_matches_shared_rule_and_keeps_its_own_warning(caplog) -> None:
    """decision_curve keeps its own warning text but selects exactly the rows the shared rule selects."""
    y = np.array([0, 1, 2, 1, 0], dtype=float)
    s = np.array([0.1, 0.9, 0.5, 0.7, 0.2])
    with caplog.at_level(logging.WARNING, logger=dc.logger.name):
        yt, ys = dc._finite_binary(y, s)
    ref_y, ref_s = _finite_binary(y, s)
    assert yt.tolist() == ref_y.tolist()
    assert ys.tolist() == ref_s.tolist()
    assert any("decision curve: dropped 1 of 5" in r.getMessage() for r in caplog.records)
