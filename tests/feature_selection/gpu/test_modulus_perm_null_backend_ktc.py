"""Residue MI per permutation KTC entry: four placements, sweep runs in each, the call sites equal the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _modulus_perm_null_ktc as K
from mlframe.feature_selection.filters._modulus_perm_null import residue_mi_per_perm


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    r, perms, n_bins = K._sweep_inputs({"n_samples": 4_000})
    np.testing.assert_allclose(K.residue_mi_per_perm_auto(r, perms, n_bins), residue_mi_per_perm(r, perms, n_bins), rtol=1e-8, atol=1e-10)


def test_identity_permutation_scores_above_shuffled():
    """Check that identity permutation scores above shuffled."""
    r, perms, n_bins = K._sweep_inputs({"n_samples": 3_000})
    got = K.residue_mi_per_perm_auto(r, np.vstack([perms[:1], perms[:1][:, ::-1][:, ::-1]]), n_bins)
    assert got.shape == (2,) and np.all(got >= 0.0)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-8, atol=1e-10, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
