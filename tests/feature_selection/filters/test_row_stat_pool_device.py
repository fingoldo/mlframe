"""The device pool ranking of the row-statistic family equals the host loop: the same screened columns, the same MI of the values and of the distance from the median, the same pool."""

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _gain_stats_codes_gpu as codes_gpu
from mlframe.feature_selection.filters import _row_stat_fe as rs
from mlframe.feature_selection.filters._cuda_probe import cuda_ok
from mlframe.feature_selection.filters._row_stat_pool_gpu import _sorted_median, pool_scores_device

pytestmark = pytest.mark.skipif(not cuda_ok(cp), reason="no usable CUDA device")


def _case(n=30000, k=40, seed=0):
    """Columns with NaNs and infinities, a three-valued column, a mostly-missing column and a spread signal, with the labels and the sampled rows."""
    r = np.random.default_rng(seed)
    data = {f"c{j}": r.normal(size=n).astype(np.float32) for j in range(k)}
    data["c1"][r.random(n) < 0.1] = np.nan
    data["c2"][::97] = np.inf
    data["c3"] = r.integers(0, 3, n).astype(np.float32)
    data["c4"][r.random(n) < 0.99] = np.nan
    y = ((np.abs(data["c5"]) > 1.0) ^ (data["c6"] > 0.3)).astype(np.int64)
    rows = np.sort(r.choice(n, 20000, replace=False))
    return pd.DataFrame(data), y, rows


def test_sorted_median_equals_numpy():
    """The median of the finite prefix of a sorted row is ``np.median`` of those values, odd and even counts."""
    r = np.random.default_rng(1)
    for m in (1, 2, 7, 10, 1001):
        v = r.normal(size=m).astype(np.float32)
        s = cp.sort(cp.asarray(np.concatenate([v, np.full(5, np.inf, np.float32)])[None, :]), axis=1)
        assert float(_sorted_median(cp, s, cp.asarray([m]))[0]) == float(np.median(v))


def test_device_pool_equals_host(monkeypatch):
    """Screened columns and both MI vectors match the host loop, and ``_pool_columns`` returns the same pool on both routes."""
    X, y, rows = _case()
    codes = y[rows]
    cols = list(X.columns)
    got = pool_scores_device(X, cols, rows, codes, 2, min_rows=rs._MIN_ROWS, few_cap=rs.FEW_CLASSES_MAX, n_bins=rs.N_MI_BINS, dtype=rs._crit_np_dtype())
    assert got is not None
    kept, mi_v, mi_s = got
    assert "c3" not in kept and "c4" not in kept and "c1" in kept and "c2" in kept
    xs = []
    for c in kept:
        x = np.asarray(X[c].to_numpy(), dtype=rs._crit_np_dtype())[rows]
        f = np.isfinite(x)
        xs.append(np.where(f, x, np.median(x[f])))
    host_v = codes_gpu.plugin_mi_columns([x[::2] for x in xs], rs.N_MI_BINS, codes[::2], 2)
    host_s = codes_gpu.plugin_mi_columns([np.abs(x - np.median(x))[::2] for x in xs], rs.N_MI_BINS, codes[::2], 2)
    np.testing.assert_allclose(mi_v, host_v, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(mi_s, host_s, rtol=1e-9, atol=1e-12)
    dev_pool = rs._pool_columns(X, cols, rows, codes, 2)
    monkeypatch.setattr(codes_gpu, "quantile_codes_on_device", lambda *a, **k: False)
    assert rs._pool_columns(X, cols, rows, codes, 2) == dev_pool
    assert dev_pool[:2] == ["c5", "c6"] or set(dev_pool[:2]) == {"c5", "c6"}


def test_pool_columns_takes_the_device_route(monkeypatch):
    """With the device chosen, the pool comes from :func:`pool_scores_device`."""
    import mlframe.feature_selection.filters._row_stat_pool_gpu as pg

    X, y, rows = _case(k=8)
    calls = []
    real = pg.pool_scores_device
    monkeypatch.setattr(codes_gpu, "quantile_codes_on_device", lambda *a, **k: True)
    monkeypatch.setattr(pg, "pool_scores_device", lambda *a, **k: calls.append(1) or real(*a, **k))
    rs._pool_columns(X, list(X.columns), rows, y[rows], 2)
    assert calls
