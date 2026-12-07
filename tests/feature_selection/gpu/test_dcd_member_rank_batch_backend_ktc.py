"""DCD member-rank MI KTC entry: four placements, sweep runs in each, the call site equals the host kernel."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._dynamic_cluster_discovery import _dcd_member_rank_batch_ktc as K
from mlframe.feature_selection.filters._dynamic_cluster_discovery._dcd_member_rank_batch import _mi_loop_parallel, batched_member_relevance


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_kernel():
    """Check that call site equals host kernel."""
    fd, cand, y, nbins = K._sweep_inputs({"n_samples": 5_000})
    got = K.mi_loop_parallel_auto(fd, cand, y, nbins)
    np.testing.assert_allclose(got, _mi_loop_parallel(fd, cand, y, nbins), rtol=1e-9, atol=1e-12)


def test_batched_member_relevance_without_conditioning_uses_the_call_site():
    """Check that batched member relevance without conditioning uses the call site."""
    fd, cand, y, nbins = K._sweep_inputs({"n_samples": 5_000})
    got = batched_member_relevance(fd, cand, y, [], nbins)
    np.testing.assert_allclose(got, _mi_loop_parallel(fd, cand, y, nbins), rtol=1e-9, atol=1e-12)
    assert got[0] > got[-1] >= 0.0


def test_empty_candidates():
    """Check that empty candidates."""
    fd, _, y, nbins = K._sweep_inputs({"n_samples": 1_000})
    assert K.mi_loop_parallel_auto(fd, np.empty(0, dtype=np.int64), y, nbins).shape == (0,)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
