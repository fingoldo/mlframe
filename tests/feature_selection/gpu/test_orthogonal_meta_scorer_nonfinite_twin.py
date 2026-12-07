"""Device pairwise-complete Spearman and Pearson of |x - mean(x)| match the pandas calls of the host loop for two seeds; the max abs error is printed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

import mlframe.feature_selection.filters._orthogonal_meta_scorer_nonfinite_twin_gpu as twin


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _host_scores(columns, y):
    """The host loop's two pandas correlations per column, signed: Spearman, and Pearson of ``(x - mean(x)).abs()`` with ``y``."""
    ys = pd.Series(y)
    out = np.empty((len(columns), 2), dtype=np.float64)  # Intentional float64: host reference values
    for k, col in enumerate(columns):
        xs = pd.Series(col)
        out[k, 0] = float(xs.corr(ys, method="spearman"))
        out[k, 1] = float((xs - float(xs.mean())).abs().corr(ys, method="pearson"))
    return out


def _case(seed, n=900, C=4):
    """Columns with missing values at different rates (one kept finite) and a target with missing rows."""
    rng = np.random.default_rng(seed)
    cols = []
    for k in range(C):
        x = rng.normal(size=n) + (0.3 * rng.normal(size=n) if k % 2 else 0.0)
        x = x * (1.0 + k)
        x[rng.random(n) < 0.05 * (k + 1)] = np.nan
        cols.append(x)
    y = cols[0] ** 2 - np.abs(cols[1]) + 0.3 * rng.normal(size=n)
    y[rng.random(n) < 0.05] = np.nan
    return cols, y


@pytest.mark.parametrize("real", ["double", "float"])
@pytest.mark.parametrize("seed", [0, 1])
def test_nonfinite_column_scores_device_matches_host(seed, real):
    """``nonfinite_column_scores_dev`` matches the host pandas Spearman and Pearson scores of each column, within 1e-9 in double and 1e-5 in float."""
    _needs_gpu()
    cols, y = _case(seed)
    dev = twin.nonfinite_column_scores_dev(cols, y, real=real)
    assert dev is not None
    host = _host_scores(cols, y)
    err = float(np.max(np.abs(dev - host)))
    print(f"orthogonal_meta nonfinite twin seed={seed} real={real} max abs err={err:.3e}")
    assert err < (1e-9 if real == "double" else 1e-5)


def test_returns_none_without_cuda(monkeypatch):
    """``nonfinite_column_scores_dev`` returns ``None`` when ``cuda_available_for_run`` reports that no CUDA device is usable."""
    monkeypatch.setattr(twin, "cuda_available_for_run", lambda: False)
    cols, y = _case(0)
    assert twin.nonfinite_column_scores_dev(cols, y) is None
