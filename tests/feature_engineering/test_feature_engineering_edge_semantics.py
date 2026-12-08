"""Edge semantics of feature-engineering helpers: quantiles with inf, name formatting, caps, fills."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_engineering import bayesian
from mlframe.feature_engineering._numerical_counts import compute_nunique_modes_quantiles_numpy
from mlframe.feature_engineering.anchor import anchor_ewm_features


def test_quantiles_with_inf_are_not_nan() -> None:
    """A single inf must not turn interpolated quantiles into NaN."""
    res = compute_nunique_modes_quantiles_numpy(np.array([1.0, 2.0, np.inf]))
    quantiles = res[5 : 5 + 5]
    assert len(quantiles) == 5
    assert not any(np.isnan(q) for q in quantiles)
    assert quantiles[2] == 2.0


def test_ewm_anchor_names_keep_fractional_half_life() -> None:
    """Distinct fractional half-lives yield distinct output keys."""
    label = np.arange(20, dtype=np.float64)
    is_anchor = np.zeros(20, dtype=bool)
    is_anchor[::3] = True
    a = anchor_ewm_features(label, is_anchor, half_life_rows=2.5)
    b = anchor_ewm_features(label, is_anchor, half_life_rows=2.9)
    assert set(a) != set(b)
    assert "ewm_anchor_value_H2.5" in a


def test_bocpd_numpy_fallback_keeps_cap_plus_one() -> None:
    """The NumPy fallback keeps run lengths 0..max_run_length like the njit kernel (expected run length can reach the cap)."""
    seg = np.zeros(30, dtype=np.float64)
    idx = np.arange(30)
    p = np.empty(30)
    ex = np.empty(30)
    mx = np.empty(30)
    bayesian._bocpd_numpy_segment(seg, idx, 0.001, 0.0, 1.0, 1.0, 1.0, 3, p, ex, mx)
    assert mx.max() == 3.0


def test_weighted_block_not_skipped_for_substring_names() -> None:
    """A column whose name contains the weighting var's name still gets a weighted block."""
    from mlframe.feature_engineering._timeseries_emit import _emit_weighted

    window = pd.DataFrame({"vol": [1.0, 2.0, 3.0], "vol_ratio": [1.0, 2.0, 4.0]})
    row_features: list = []
    _emit_weighted(
        "vol_ratio",
        window["vol_ratio"].values,
        window.index,
        ["vol"],
        window,
        {},
        ["mean"],
        "ds",
        "_",
        row_features,
        [],
        False,
    )
    assert row_features


def test_ratio_na_fill_default_when_dict_lacks_keys() -> None:
    """na_fills without the column or '' key falls back to the module default instead of None."""
    from mlframe.feature_engineering import _timeseries_emit as te

    seen: dict = {}

    def fake(num, den, span_correction, na_fill):
        """Capture na_fill."""
        seen["na_fill"] = na_fill
        return np.ones(len(num))

    orig = te.smart_ratios
    te.smart_ratios = fake
    try:
        te._emit_ratios("price", np.array([1.0, 2.0, 3.0]), {}, {}, {"other": 0.0}, "ds", "_", [], [], False)
    finally:
        te.smart_ratios = orig
    assert seen["na_fill"] == te._DEFAULT_NA_FILL


def test_neighbor_sum_all_placeholder_is_nan() -> None:
    """With fewer snapshots than k, a row with no real neighbours gets NaN, not 0.0, for the sum."""
    from mlframe.feature_engineering.cross_sectional_neighbors import compute_cross_sectional_neighbor_features

    pytest.importorskip("polars")
    df = pd.DataFrame({"t": [0, 1], "f": [1.0, 2.0]})
    out = compute_cross_sectional_neighbor_features(df, "t", ["f"], k=3, agg_stats=("sum",))
    col = [c for c in out.columns if c.endswith("_sum")]
    assert col
    vals = out[col[0]].to_numpy()
    assert not np.any(vals == 0.0)
