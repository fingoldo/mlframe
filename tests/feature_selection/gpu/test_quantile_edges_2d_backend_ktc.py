"""Quantile-edges KTC entry: four placements, sweep runs in each, the edges equal ``np.percentile`` and the batch discretiser keeps its codes."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters.discretization import _quantile_radix_ktc as K
from mlframe.feature_selection.filters.discretization import discretize_2d_quantile_batch


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("dtype", [np.float32, np.float64])  # Intentional float64: the double column is one of the two host input widths
def test_call_site_equals_percentile(dtype):
    """Check that call site equals percentile."""
    block, q = K._sweep_inputs({"n_samples": 3_000})
    block = block.astype(dtype)
    np.testing.assert_allclose(K.quantile_edges_auto(block, q), np.percentile(block, q, axis=0), rtol=1e-9, atol=1e-9)


def test_empty_block_takes_the_host():
    """Check that empty block takes the host."""
    q = np.linspace(0.0, 100.0, 5)
    assert K.quantile_edges_auto(np.empty((0, 3), dtype=np.float32), q).shape == (5, 3)


def test_batch_discretiser_codes_follow_percentile_edges():
    """Check that batch discretiser codes follow percentile edges."""
    block, _ = K._sweep_inputs({"n_samples": 2_000})
    codes = discretize_2d_quantile_batch(block, n_bins=10, dtype=np.int16, assume_finite=True)
    edges = np.percentile(block, np.linspace(0, 100, 11), axis=0)
    want = np.stack([np.searchsorted(edges[1:-1, j], block[:, j], side="right") for j in range(block.shape[1])], axis=1)
    np.testing.assert_array_equal(codes, want)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
