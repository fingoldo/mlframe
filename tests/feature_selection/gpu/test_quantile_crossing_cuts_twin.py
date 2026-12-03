"""Device quantile crossing cuts match the host ``_quantile_crossing_cuts`` on two seeds, including a column with heavy ties."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._quantile_bin_stages import _quantile_crossing_cuts
from mlframe.feature_selection.filters._quantile_crossing_cuts_twin_gpu import quantile_crossing_cuts_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _column(seed, n=2001):
    """A continuous column and a rounded copy with ties that straddle the bin boundaries."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return np.round(x, 1) if seed % 2 else x


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("n_bins", [4, 10])
def test_quantile_crossing_cuts_device_matches_host(seed, n_bins):
    """``quantile_crossing_cuts_dev`` returns the same crossing flags, start indices and cut values as the host ``_quantile_crossing_cuts``, exactly."""
    _needs_gpu()
    x = _column(seed)
    h_any, h_cross, h_cuts, h_starts = _quantile_crossing_cuts(x.size, n_bins, x.copy())
    out = quantile_crossing_cuts_dev(x.size, n_bins, x)
    assert out is not None
    d_any, d_cross, d_cuts, d_starts = out
    assert bool(d_any) == bool(h_any)
    assert np.array_equal(np.asarray(d_cross), np.asarray(h_cross))
    assert np.array_equal(np.asarray(d_starts), np.asarray(h_starts))
    max_err = float(np.max(np.abs(np.asarray(d_cuts) - np.asarray(h_cuts)))) if h_cuts.size else 0.0
    print(f"seed {seed} n_bins {n_bins} max abs error {max_err}")
    assert max_err == 0.0
