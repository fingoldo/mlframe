"""Joining the selection fate onto ``column_stats_`` leaves a column the provenance does not list out of the output, without pandas' downcasting warning on an object column."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pandas as pd

from mlframe.feature_selection.filters._column_stats import join_provenance


def _estimator() -> SimpleNamespace:
    """An estimator with three columns of statistics and a provenance that lists only two of them."""
    stats = pd.DataFrame({"column": ["a", "b", "c"]})
    provenance = pd.DataFrame({"feature_name": ["a", "b"], "in_output": [True, False], "origin": ["raw", "raw"]})
    return SimpleNamespace(column_stats_=stats, fe_provenance_=provenance)


def test_a_column_the_provenance_does_not_list_is_not_in_the_output() -> None:
    """A column the provenance leaves out gets in_output False and the column stays boolean."""
    est = _estimator()
    join_provenance(est)
    assert dict(zip(est.column_stats_["column"], est.column_stats_["in_output"])) == {"a": True, "b": False, "c": False}
    assert est.column_stats_["in_output"].dtype == bool


def test_the_join_raises_no_future_warning() -> None:
    """The join runs under an error filter for FutureWarning without raising."""
    est = _estimator()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        join_provenance(est)
    assert "in_output" in est.column_stats_.columns and est.column_stats_["in_output"].dtype == bool
