"""The device quantile binning gives the host radix kernel's codes, and quantile_bin_block_fast routes a large float32 block through the KTC entry."""

import numpy as np
import pytest

from mlframe.feature_selection.filters.discretization import _quantile_bin_gpu as G
from mlframe.feature_selection.filters.discretization._quantile_radix import quantile_bin_block_fast, quantile_bin_block_radix

pytest.importorskip("cupy")


def _block(k, n, seed=0):
    """Gaussian columns with rounded, constant, two-valued and signed-zero ones."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((k, n)).astype(np.float32)
    v[::5] = np.round(v[::5] * 0.3)
    v[1] = 0.0
    v[2] = (v[2] > 1.0).astype(np.float32)
    v[3, ::2] = -0.0
    return v


@pytest.mark.parametrize("two_class", [False, True])
@pytest.mark.parametrize("shape,n_bins", [((12, 5000), 10), ((9, 4001), 7), ((6, 777), 3)])
def test_device_codes_equal_host(shape, n_bins, two_class):
    """Same int16 code for every value."""
    v = _block(*shape)
    want = np.empty(v.shape, np.int16)
    quantile_bin_block_radix(v, n_bins, want, two_class)
    got = G.quantile_codes_device(v, n_bins, two_class)
    np.testing.assert_array_equal(got.get(), want)


def test_fast_route_goes_through_the_entry(monkeypatch):
    """A large float32 block with int16 codes is binned by quantile_bin_block_auto, with the host kernel's codes."""
    from mlframe.feature_selection.filters.discretization import _quantile_radix as R

    v = _block(8, max(R._RADIX_SORT_MIN_SIZE, 4096))
    calls = []
    orig = G.quantile_bin_block_auto

    def spy(*a, **k):
        """Record the routed call."""
        calls.append(a[0].shape)
        return orig(*a, **k)

    monkeypatch.setattr(G, "quantile_bin_block_auto", spy)
    got = np.empty(v.shape, np.int16)
    quantile_bin_block_fast(v, 10, got, False)
    want = np.empty(v.shape, np.int16)
    quantile_bin_block_radix(v, 10, want, False)
    assert calls == [v.shape]
    np.testing.assert_array_equal(got, want)
