"""Adaptive-nbins edge KTC entries: four placements, sweep runs in each, the call sites equal the host edge builders."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _adaptive_nbins_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._adaptive_nbins import _edges_from_quantiles, _edges_from_uniform

_ENTRIES = (("quantile", K._q_auto), ("uniform", K._u_auto))


@pytest.mark.parametrize("spec", [K._Q_SPEC, K._U_SPEC])
def test_registered_with_four_placements(spec):
    """Check that registered with four placements."""
    assert spec is not None and tuple(spec.residencies) == F.SWEEP_PLACEMENTS


def test_call_sites_equal_host_functions():
    """Check that call sites equal host functions."""
    x, _ = K._sweep_inputs({"n_samples": 5_000})
    x[::97] = np.nan
    np.testing.assert_allclose(K.edges_from_quantiles_auto(x, 16), _edges_from_quantiles(x, 16), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(K.edges_from_uniform_auto(x, 16), _edges_from_uniform(x, 16), rtol=1e-9, atol=1e-12)


def test_degenerate_columns_give_empty_edges():
    """Check that degenerate columns give empty edges."""
    const = np.full(100, 3.0)
    assert K.edges_from_quantiles_auto(const, 8).size == 0 and K.edges_from_uniform_auto(const, 8).size == 0
    assert K.edges_from_quantiles_auto(np.arange(10.0), 1).size == 0


def test_facts_path_stays_on_host():
    """Check that facts path stays on host."""
    x = np.repeat(np.arange(5.0), 20)
    vals, counts = np.unique(x, return_counts=True)
    np.testing.assert_array_equal(K.edges_from_quantiles_auto(x, 4, (vals, counts)), _edges_from_quantiles(x, 4, (vals, counts)))


@pytest.mark.parametrize("entry", _ENTRIES, ids=[e[0] for e in _ENTRIES])
@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(entry, scenario):
    """Check that sweep runs in every placement."""
    _, a = entry
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
