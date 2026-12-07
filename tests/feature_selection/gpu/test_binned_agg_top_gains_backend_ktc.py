"""Permutation top-gain KTC entry: four placements, sweep runs in each, the call site equals the host loop."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _binned_agg_top_gains_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_loop():
    """Check that call site equals host loop."""
    prep, sums, means, nc = K._sweep_state()
    u = np.random.default_rng(3).random((600, nc))
    np.testing.assert_allclose(K.top_gains_auto(u, prep, sums, means), K._host_numpy(u, prep, sums, means), atol=1e-9)


def test_njit_host_loop_equals_numpy_reference():
    """Check that njit host loop equals numpy reference."""
    prep, sums, means, nc = K._sweep_state()
    u = np.random.default_rng(5).random((700, nc))
    np.testing.assert_allclose(K._host(u, prep, sums, means), K._host_numpy(u, prep, sums, means), atol=1e-9)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1


@pytest.mark.parametrize("variant", ["once", "twice"])
def test_device_variants_equal_host(variant):
    """Check that device variants equal host."""
    pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._binned_agg_linear_usability_host_work_twin_gpu import top_gains_dev

    prep, sums, means, nc = K._sweep_state()
    u = np.random.default_rng(7).random((900, nc))
    got = top_gains_dev(prep, sums, means, u, variant=variant)
    assert got is not None
    assert np.allclose(got, K._host(u, prep, sums, means), atol=1e-9, equal_nan=True)
