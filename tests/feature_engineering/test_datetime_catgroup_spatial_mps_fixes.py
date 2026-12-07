"""Regression tests for the 2026-11-30 audit findings 04-F1, 04-F2, 05-F1 and 05-F2 (feature engineering)."""

import itertools

import numpy as np
import pandas as pd
import polars as pl


def test_w1130_04_f1_date_features_tolerate_nat() -> None:
    """A NaT in a datetime column yields NaN date parts (as polars yields nulls) instead of raising IntCastingNaNError."""
    from mlframe.feature_engineering.basic import create_date_features

    df = pd.DataFrame({"d": pd.to_datetime(["2020-01-01", None, "2020-06-15"])})
    out = create_date_features(df, ["d"], methods={"month": np.int8, "week_of_year": np.int16, "is_weekend": np.int8})
    assert out["d_month"].isna().tolist() == [False, True, False]
    assert out["d_week_of_year"].isna().tolist() == [False, True, False]
    assert out["d_is_weekend"].isna().tolist() == [False, True, False]
    assert out["d_month"].iloc[0] == 1
    pl_out = create_date_features(pl.from_pandas(df), ["d"], methods={"month": np.int8})
    assert pl_out["d_month"].is_null().to_list() == [False, True, False]


def test_w1130_04_f1_no_nat_keeps_integer_dtype() -> None:
    """Without missing values the requested integer dtype is preserved."""
    from mlframe.feature_engineering.basic import create_date_features

    df = pd.DataFrame({"d": pd.to_datetime(["2020-01-01", "2020-06-15"])})
    out = create_date_features(df, ["d"], methods={"month": np.int8})
    assert out["d_month"].dtype == np.int8


def test_w1130_04_f2_noise_columns_not_merged() -> None:
    """Pure-noise categorical columns are not concatenated into a high-cardinality composite."""
    from mlframe.feature_engineering.categorical_group_concat import discover_categorical_groups

    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({f"c{i}": rng.integers(0, 4, n).astype(str) for i in range(5)})
    y = rng.integers(0, 2, n)
    groups = discover_categorical_groups(df, list(df.columns), y)
    assert groups and all(len(g) == 1 for g in groups)


def test_w1130_04_f2_real_interaction_still_merged() -> None:
    """A genuine XOR interaction between two columns is still discovered."""
    from mlframe.feature_engineering.categorical_group_concat import discover_categorical_groups

    rng = np.random.default_rng(1)
    n = 2000
    a = rng.integers(0, 2, n)
    b = rng.integers(0, 2, n)
    df = pd.DataFrame({"a": a.astype(str), "b": b.astype(str), "n": rng.integers(0, 4, n).astype(str)})
    groups = discover_categorical_groups(df, ["a", "b", "n"], a ^ b)
    assert ["a", "b"] in groups


def test_w1130_05_f1_coincident_rows_do_not_see_own_label() -> None:
    """With coordinates triplicated, the k=1 neighbour of a row is never the row itself (its own label stays out of the ring)."""
    from mlframe.feature_engineering.spatial import knn_aggregate

    rng = np.random.default_rng(0)
    base = rng.normal(size=(60, 2))
    coords = np.repeat(base, 3, axis=0)
    labels = np.arange(coords.shape[0], dtype=np.float64)
    out = knn_aggregate(coords, coords, labels, k=1, agg_fns=("mean",))
    assert not np.any(out["mean"] == labels)
    same_site = np.repeat(np.arange(60), 3)
    own_site = labels[np.repeat(np.arange(60) * 3, 3)]
    assert np.all(same_site[out["mean"].astype(int)] == same_site) and own_site.size == labels.size


def test_w1130_05_f1_finite_filter_maps_self_index() -> None:
    """A non-finite reference row earlier in the pool shifts tree indices; the self entry is still removed."""
    from mlframe.feature_engineering.spatial import knn_aggregate

    coords = np.array([[np.nan, 0.0], [0.0, 0.0], [0.0, 0.0], [5.0, 5.0]])
    labels = np.array([9.0, 1.0, 2.0, 3.0])
    out = knn_aggregate(coords, coords, labels, k=1, agg_fns=("mean",))
    assert out["mean"][1] == 2.0 and out["mean"][2] == 1.0


def _brute_force_best(prices: np.ndarray, tc: float) -> float:
    """Exhaustive best profit over every position sequence with fraction transaction costs."""
    deltas = np.diff(prices)
    best = -np.inf
    for seq in itertools.product((-1, 0, 1), repeat=len(deltas)):
        prev, total = 0, 0.0
        for t, pos in enumerate(seq):
            trades = 0 if pos == prev else (prev != 0) + (pos != 0)
            total += pos * deltas[t] - trades * tc * prices[t]
            prev = pos
        best = max(best, total)
    return float(best)


def test_w1130_05_f2_mps_dp_is_jitted_and_optimal() -> None:
    """The DP forward pass is a compiled numba kernel and still finds the optimal sequence."""
    import numba

    from mlframe.feature_engineering import mps

    if not numba.config.DISABLE_JIT:
        assert hasattr(mps._mps_dp_forward, "py_func")
    prices = np.array([10.0, 11.0, 9.0, 12.0, 12.5, 10.0, 11.5])
    tc = 0.01
    positions, _ = mps.find_best_mps_sequence(prices, prices, tc, True, optimize_consecutive_regions=False)
    deltas = np.diff(prices)
    total, prev = 0.0, 0
    for t, pos in enumerate(positions.tolist()):
        trades = 0 if pos == prev else (prev != 0) + (pos != 0)
        total += pos * deltas[t] - trades * tc * prices[t]
        prev = pos
    assert abs(total - _brute_force_best(prices, tc)) < 1e-9
