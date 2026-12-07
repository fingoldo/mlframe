"""The partition + njit read-out of ``global_order_stats`` equals the numpy / scipy definitions (median, 10 % trimmed mean, q10, q90, iqr, min, max); a NaN column keeps the numpy path."""

import numpy as np
import pytest
from scipy.stats import trim_mean

from mlframe.feature_selection.filters import _target_encoding_order_stats as T


def _reference(y: np.ndarray) -> dict:
    """The definitions the module documents, from numpy and scipy directly."""
    q10, q90 = float(np.quantile(y, 0.10)), float(np.quantile(y, 0.90))
    return {"median": float(np.median(y)), "trimmed_mean": float(trim_mean(y, 0.10)), "q10": q10, "q90": q90, "iqr": q90 - q10, "min": float(y.min()), "max": float(y.max())}


@pytest.mark.parametrize("n", [1, 2, 3, 9, 10, 11, 99, 1_000, 20_001])
@pytest.mark.parametrize("kind", ["normal", "ties", "constant"])
def test_matches_numpy_definitions(n, kind):
    """Every stat agrees with the reference to round-off, for odd and even sizes, ties and a constant column."""
    rng = np.random.default_rng(5)
    y = {"normal": rng.standard_normal(n), "ties": np.round(rng.standard_normal(n), 1), "constant": np.full(n, 2.5)}[kind]
    got = T.global_order_stats(y, list(T.ORDER_STATS))
    ref = _reference(y)
    assert list(T.ORDER_STATS), "the registry of order statistics must not be empty"
    for s in T.ORDER_STATS:
        assert got[s] == pytest.approx(ref[s], rel=1e-12, abs=1e-12), (s, n, kind)


def test_subset_of_stats_returns_only_those():
    """Only the requested stats come back."""
    y = np.random.default_rng(1).standard_normal(500)
    got = T.global_order_stats(y, ["median", "iqr"])
    assert set(got) == {"median", "iqr"}


def test_nan_column_keeps_the_numpy_path():
    """A column holding NaN is not partitioned (NaN sorts last); non-finite results are reported as 0.0 as before."""
    y = np.random.default_rng(2).standard_normal(300)
    y[5] = np.nan
    got = T.global_order_stats(y, list(T.ORDER_STATS))
    assert all(np.isfinite(v) for v in got.values())
    assert got["median"] == 0.0
