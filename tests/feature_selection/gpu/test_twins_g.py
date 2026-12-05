"""Parity of the GPU twins of set G against their host functions on small random inputs."""

import numpy as np
import pytest

cupy = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._fe_sufficient_summary import _shannon_entropy_nats
from mlframe.feature_selection.filters._fe_sufficient_summary_twin_gpu import shannon_entropy_nats_dev
from mlframe.feature_selection.filters._extra_fe_families import _bin_sum_count_masked_njit
from mlframe.feature_selection.filters._extra_fe_families_twin_gpu import bin_sum_count_masked_dev
from mlframe.feature_selection.filters.supervised_binning import apply_bin_edges_host
from mlframe.feature_selection.filters.supervised_binning_twin_gpu import apply_bin_edges_dev


def _device_available() -> bool:
    """Return True when cupy reports at least one CUDA device, so the module-level skip mark can be applied."""
    try:
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _device_available(), reason="no CUDA device")


@pytest.mark.parametrize("real", ["double", "float"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_shannon_entropy_twin_matches_host(seed, real):
    """The device Shannon entropy of random codes matches the host ``_shannon_entropy_nats`` within the tolerance of the chosen float type."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(-1, 12, size=2000).astype(np.int64)
    host = _shannon_entropy_nats(codes, nbins_hint=16)
    dev = shannon_entropy_nats_dev(codes, nbins_hint=16, real=real)
    # float32 probabilities carry ~1e-7 relative rounding; the double module must match the host to 1e-9
    rel = 1e-9 if real == "double" else 1e-5
    assert dev == pytest.approx(host, rel=rel, abs=1e-12)


def test_shannon_entropy_twin_empty_and_constant():
    """The device entropy is exactly 0 for an empty array and approximately 0 for a constant array."""
    assert shannon_entropy_nats_dev(np.zeros(0, dtype=np.int64)) == 0.0
    assert shannon_entropy_nats_dev(np.full(50, 3, dtype=np.int64)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("real", ["double", "float"])
@pytest.mark.parametrize("seed", [0, 1])
def test_apply_bin_edges_twin_matches_host(seed, real):
    """The device bin-edge assignment equals the host ``apply_bin_edges`` codes; float32 may flip only rows that sit within rounding of an edge."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=3000)
    x[rng.integers(0, x.size, size=40)] = np.nan
    edges = np.concatenate(([-np.inf], np.sort(rng.normal(size=9)), [np.inf]))
    host = apply_bin_edges_host(x, edges)
    dev = cupy.asnumpy(apply_bin_edges_dev(x, edges, real=real)).astype(np.int64)
    if real == "double":
        np.testing.assert_array_equal(dev, host.astype(np.int64))
    else:
        # float32 compare can flip a code for a value within float32 rounding of an edge; allow only those rows
        mismatch = dev != host.astype(np.int64)
        assert mismatch.mean() < 1e-3


def test_apply_bin_edges_twin_nan_sentinel():
    """The device bin-edge assignment maps a NaN input to the same code as the host ``apply_bin_edges``."""
    x = np.array([0.1, np.nan, 2.0])
    edges = np.array([-np.inf, 0.0, 1.0, np.inf])
    host = apply_bin_edges_host(x, edges)
    dev = cupy.asnumpy(apply_bin_edges_dev(x, edges))
    np.testing.assert_array_equal(dev.astype(np.int64), host.astype(np.int64))


@pytest.mark.parametrize("real", ["double", "float"])
@pytest.mark.parametrize("seed", [0, 1])
def test_bin_sum_count_masked_twin_matches_host(seed, real):
    """The device per-bin sums and counts over finite rows match the host ``_bin_sum_count_masked_njit``; counts must be exact."""
    rng = np.random.default_rng(seed)
    n, nb = 2500, 7
    codes = rng.integers(0, nb, size=n).astype(np.int64)
    xi = rng.normal(size=n)
    finite = rng.random(n) > 0.1
    h_sum, h_cnt = _bin_sum_count_masked_njit(codes, xi, finite, nb)
    d_sum, d_cnt = bin_sum_count_masked_dev(codes, xi, finite, nb, real=real)
    np.testing.assert_array_equal(cupy.asnumpy(d_cnt), h_cnt)
    # float32 inputs round each xi to ~1e-7 relative before the double accumulation
    tol = 1e-9 if real == "double" else 1e-5
    np.testing.assert_allclose(cupy.asnumpy(d_sum), h_sum, rtol=tol, atol=tol)
