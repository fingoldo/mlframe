"""Percentile-rank-in-sorted KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _grouped_quantile_ranks_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._grouped_quantile_ranks import _pct_rank_in_sorted


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function_with_ties_nan_and_infinities():
    """Check that call site equals host function with ties nan and infinities."""
    x, sv = K._sweep_inputs({"n_samples": 4_000})
    x[5], x[6] = np.inf, -np.inf
    np.testing.assert_allclose(K.pct_rank_in_sorted_auto(sv, x), _pct_rank_in_sorted(sv, x), rtol=1e-6, atol=1e-6)


def test_empty_reference_gives_neutral_rank_and_empty_queries_give_empty_result():
    """Check that empty reference gives neutral rank and empty queries give empty result."""
    x = np.asarray([0.1, np.nan, 3.0])
    np.testing.assert_allclose(K.pct_rank_in_sorted_auto(np.zeros(0), x), 0.5)
    assert K.pct_rank_in_sorted_auto(np.arange(5.0), np.zeros(0)).shape == (0,)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-6, atol=1e-6, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
