"""Device groupby mean and sample std (ddof 1) match pandas for two seeds, including singleton and missing-key groups; the max abs error is printed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

import mlframe.feature_selection.filters._grouped_agg_moments_twin_gpu as twin


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _case(seed, n=3000, G=40, C=3):
    """Integer group codes with a few missing keys (-1), a singleton group, and numeric columns with missing values."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, G - 1, size=n).astype(np.int64)
    codes[rng.random(n) < 0.02] = -1
    codes[codes == G - 2] = G - 3
    codes[np.flatnonzero(codes == 0)[0]] = G - 1
    X = rng.normal(size=(n, C)) * np.array([1.0, 30.0, 0.01])
    X[rng.random((n, C)) < 0.05] = np.nan
    return codes, X


def _host(codes, X, G):
    """pandas groupby mean and std(ddof=1) per (group, column), groups with missing keys dropped; NaN where pandas gives NaN."""
    mean = np.full((G, X.shape[1]), np.nan)
    std = np.full((G, X.shape[1]), np.nan)
    keep = codes >= 0
    for c in range(X.shape[1]):
        df = pd.DataFrame({"g": codes[keep], "x": X[keep, c]})
        gb = df.groupby("g")["x"]
        mean[gb.mean().index.to_numpy(), c] = gb.mean().to_numpy()
        std[gb.std(ddof=1).index.to_numpy(), c] = gb.std(ddof=1).to_numpy()
    return mean, std


@pytest.mark.parametrize("real", ["double", "float"])
@pytest.mark.parametrize("seed", [0, 1])
def test_group_moments_device_matches_pandas(seed, real):
    """The device groupby mean and sample std match pandas, with NaN placement identical on both sides; error bound 1e-9 (double) or 1e-4 (float)."""
    _needs_gpu()
    G = 40
    codes, X = _case(seed, G=G)
    dev = twin.group_moments_dev(codes, X, real=real)
    assert dev is not None
    dmean, dstd = dev
    hmean, hstd = _host(codes, X, G)
    assert np.array_equal(np.isnan(dmean), np.isnan(hmean))
    assert np.array_equal(np.isnan(dstd), np.isnan(hstd))
    fin_m = ~np.isnan(hmean)
    fin_s = ~np.isnan(hstd)
    err = max(float(np.max(np.abs(dmean[fin_m] - hmean[fin_m]))), float(np.max(np.abs(dstd[fin_s] - hstd[fin_s]))))
    print(f"grouped_agg moments twin seed={seed} real={real} max abs err={err:.3e}")
    assert err < (1e-9 if real == "double" else 1e-4)


def test_returns_none_without_cuda(monkeypatch):
    """With CUDA reported unavailable, ``group_moments_dev`` returns None instead of launching a kernel."""
    monkeypatch.setattr(twin, "cuda_available_for_run", lambda: False)
    codes, X = _case(0)
    assert twin.group_moments_dev(codes, X) is None
