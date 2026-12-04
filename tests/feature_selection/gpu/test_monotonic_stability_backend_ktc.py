"""Batched Spearman KTC entry: four placements, sweep runs in each, the call site equals the host function and the per-column scipy oracle."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _monotonic_stability_ktc as K
from mlframe.feature_selection.filters._monotonic_stability import _spearman_corr, _spearman_corr_batch


def _host_numpy(x, y):
    """Per-column ``_spearman_corr`` (scipy ``spearmanr``): the oracle."""
    return np.asarray([_spearman_corr(x[:, j], y) for j in range(x.shape[1])], dtype=np.float64)  # Intentional float64: statistic output


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function_and_oracle():
    """Check that call site equals host function and oracle."""
    x, y = K._sweep_inputs({"n_samples": 4_000})
    x[:, 1] = 3.0
    x[5, 2] = np.nan
    got = K.spearman_corr_batch_auto(x, y)
    np.testing.assert_array_equal(got, _spearman_corr_batch(x, y))
    np.testing.assert_allclose(got, _host_numpy(x, y), atol=1e-9)
    assert got[1] == 0.0 and got[2] == 0.0


def test_degenerate_target_gives_zeros():
    """Check that degenerate target gives zeros."""
    x, _ = K._sweep_inputs({"n_samples": 500})
    assert not K.spearman_corr_batch_auto(x, np.ones(500)).any()


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
