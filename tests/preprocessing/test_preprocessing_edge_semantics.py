"""Edge-case semantics of small preprocessing helpers: inf-only min/max columns, rule validation, float dtype, cluster listing, imputers."""

import logging

import numpy as np
import pandas as pd
import pytest

from mlframe.preprocessing.outliers import _nanminmax_cols, _nanminmax_cols_serial
from mlframe.preprocessing.outlier_capping_or_missing import outlier_cap_or_missing
from mlframe.preprocessing.sibling_group_cold_start_fill import sibling_group_cold_start_fill
from mlframe.preprocessing.unseen_category_imputer import UnseenCategoryImputer


@pytest.mark.parametrize("fn", [_nanminmax_cols, _nanminmax_cols_serial])
def test_inf_only_column_is_not_collapsed_to_nan(fn):
    """A column holding only +inf keeps inf/inf; an all-NaN column still collapses to NaN."""
    X = np.array([[np.inf, np.nan], [np.inf, np.nan]])
    mins, maxs = fn(X)
    assert mins[0] == np.inf and maxs[0] == np.inf
    assert np.isnan(mins[1]) and np.isnan(maxs[1])


def test_invalid_rule_rejected_for_short_columns():
    """An unknown rule raises even when the column has fewer than 4 finite values."""
    with pytest.raises(ValueError):
        outlier_cap_or_missing(pd.DataFrame({"a": [1.0, 2.0, 3.0]}), rule="foo")


@pytest.mark.parametrize("mode", ["cap", "missing_impute"])
def test_float32_column_keeps_dtype(mode):
    """A float32 column with an outlier stays float32 after treatment."""
    vals = np.r_[np.random.default_rng(0).normal(size=200), 1000.0].astype(np.float32)
    out = outlier_cap_or_missing(pd.DataFrame({"a": vals}), mode=mode)
    assert out["a"].dtype == np.float32
    assert float(out["a"].max()) < 1000.0


def test_min_count_fallback_warns(caplog):
    """When no category reaches min_count the imputer logs a warning about the fallback."""
    df = pd.DataFrame({"c": ["a", "a", "b"]})
    with caplog.at_level(logging.WARNING):
        imp = UnseenCategoryImputer(["c"], min_count=50).fit(df)
    assert imp.known_categories_["c"] == {"a", "b"}
    assert any("min_count" in r.getMessage() for r in caplog.records)


def test_nan_group_key_gets_global_fallback():
    """Rows whose group key is NaN receive the fallback value instead of NaN."""
    df = pd.DataFrame({"g": ["x", "x", np.nan], "o": [0, 0, 1], "v": [1.0, np.nan, 5.0]})
    out = sibling_group_cold_start_fill(df, group_col="g", order_col="o", value_col="v", fallback_value=7.0)
    assert len(out) == 3
    assert not out.isna().any()
    assert out.iloc[2] == 7.0


def test_cluster_members_listed_without_plot(monkeypatch):
    """list_members works with show_plot=False."""
    from mlframe.preprocessing import cluster

    calls = []
    monkeypatch.setattr(cluster, "list_cluster_members", lambda labels, true_labels: calls.append(len(labels)))
    labels = cluster.clusterize(show_plot=False, list_members=True)
    assert calls == [len(labels)]
