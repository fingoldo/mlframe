"""Cluster 41 regression: one MTRESID predicate for the chart gate and the printed report (audit 2026-11-20, finding 41-F42)."""

import inspect

from mlframe.training.reporting import _reporting_regression as rr


def test_predicate_marks_only_the_mtresid_token():
    """A T-scale label is detected, a y-scale label carrying the composite name is not."""
    assert rr._is_t_scale_composite_chart_name("MTRESID=0.1 TVT-spline-TVT_prev")
    assert not rr._is_t_scale_composite_chart_name("MTTR=3.2 TVT-spline-TVT_prev")


def test_module_has_a_single_mtresid_substring_check():
    """The predicate is defined once: the report printer calls it instead of repeating the substring test."""
    assert inspect.getsource(rr).count('"MTRESID" in') == 1
