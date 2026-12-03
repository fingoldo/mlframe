"""Parity of ``_temporal_agg_fe_rolling_twin_gpu`` with the host njit ``_rolling_stat_past_only_njit`` (all five stats, two seeds, NaNs and entities)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _temporal_agg_fe_rolling as host
from mlframe.feature_selection.filters import _temporal_agg_fe_rolling_twin_gpu as dev


def _cuda_ok() -> bool:
    """Return True when cupy reports at least one CUDA device, False on any error."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_rolling_past_only_device_matches_host(seed):
    """Device past-only rolling statistics match the host for all five stats with integer times, NaN values and groups."""
    rng = np.random.default_rng(seed)
    n, n_groups = 3000, 7
    times = np.cumsum(rng.integers(1, 5, size=n)).astype(np.int64)
    vals = rng.normal(size=n) * 3.0
    vals[rng.random(n) < 0.05] = np.nan
    groups = rng.integers(0, n_groups, size=n).astype(np.int64)
    td = 20
    worst = 0.0
    for stat in range(5):
        got = dev.rolling_stat_past_only_dev(times, vals, groups, td, stat)
        ref = host._rolling_stat_past_only_njit(times, vals, groups, td, stat, n_groups)
        assert np.array_equal(np.isnan(got), np.isnan(ref)), stat
        finite = np.isfinite(ref)
        err = float(np.max(np.abs(got[finite] - ref[finite]))) if finite.any() else 0.0
        worst = max(worst, err)
    assert worst < 1e-9, worst


@pytest.mark.parametrize("seed", [0, 1])
def test_rolling_past_only_float_times_matches_host(seed):
    """Device past-only rolling statistics match the host for all five stats with float times."""
    rng = np.random.default_rng(seed)
    n, n_groups = 3000, 7
    times = np.cumsum(rng.uniform(0.1, 2.0, size=n))
    vals = rng.normal(size=n) * 3.0
    vals[rng.random(n) < 0.05] = np.nan
    groups = rng.integers(0, n_groups, size=n).astype(np.int64)
    td = 7.3
    worst = 0.0
    for stat in range(5):
        got = dev.rolling_stat_past_only_dev(times, vals, groups, td, stat)
        ref = host._rolling_stat_past_only_njit(times, vals, groups, td, stat, n_groups)
        assert np.array_equal(np.isnan(got), np.isnan(ref)), stat
        finite = np.isfinite(ref)
        if finite.any():
            worst = max(worst, float(np.max(np.abs(got[finite] - ref[finite]))))
    assert worst < 1e-9, worst
