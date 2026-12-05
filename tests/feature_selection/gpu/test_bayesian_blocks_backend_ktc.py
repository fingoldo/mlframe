"""Bayesian-blocks edges KTC entry: four placements, sweep runs in each, call site equals the host for the default and the non-default knobs."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters.discretization import _discretization_edges as H
from mlframe.feature_selection.filters.discretization import _discretization_edges_ktc as K


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("kw", [{}, {"p0": 0.01}, {"edge_placement": "mid"}])
def test_equals_host(kw):
    """Check that equals host."""
    (x,) = K._sweep_inputs({"n_samples": 3_000})
    np.testing.assert_allclose(H._bayesian_blocks_bin_edges(x, **kw), H._bayesian_blocks_bin_edges_host(x, **kw), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
