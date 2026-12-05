"""SU pair-matrix KTC entry: four placements, sweep runs in each, the host equals the Python reference and the call site equals the host."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import correlated_features_ktc as K
from mlframe.feature_selection.filters.correlated_features import _su_pairs_python, _su_redundancy_matrix


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_host_equals_python_reference():
    """Check that host equals python reference."""
    codes, ncats, h = K._sweep_inputs({"n_samples": 4_000})
    np.testing.assert_allclose(K._host(codes, ncats, h), _su_pairs_python(codes, ncats, h), atol=1e-12)


def test_single_column_gives_zero_matrix():
    """Check that single column gives zero matrix."""
    codes, ncats, h = (v[:, :1] if v.ndim == 2 else v[:1] for v in K._sweep_inputs({"n_samples": 500}))
    np.testing.assert_array_equal(K.su_pairs_auto(codes, ncats, h), np.zeros((1, 1)))


def test_call_site_equals_host():
    """Check that call site equals host."""
    codes, ncats, h = K._sweep_inputs({"n_samples": 5_000})
    np.testing.assert_allclose(K.su_pairs_auto(codes, ncats, h), K._host(codes, ncats, h), atol=1e-12)


def test_redundancy_matrix_uses_dispatcher():
    """Check that redundancy matrix uses dispatcher."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3_000, 4))
    x[:, 1] = x[:, 0] + 0.1 * rng.standard_normal(3_000)
    su = _su_redundancy_matrix(x)
    assert su.shape == (4, 4) and su[0, 1] > su[0, 2] and np.allclose(su, su.T)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
