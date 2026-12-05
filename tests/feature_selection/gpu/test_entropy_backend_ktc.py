"""Entropy KTC entries: four placements, sweep runs in each, call sites equal the host."""

import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters.info_theory import _entropy_kernels as H
from mlframe.feature_selection.filters.info_theory import _entropy_kernels_ktc as K


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    for spec in (K._SPEC, K._MM_SPEC):
        assert spec is not None and tuple(spec.residencies) == F.SWEEP_PLACEMENTS


def test_equal_to_host():
    """Check that equal to host."""
    (f,) = K._sweep_inputs({"n_samples": 5_000})
    assert abs(K.entropy_auto(f) - H.entropy(f)) < 1e-12
    assert abs(K.entropy_miller_madow_auto(f, 10_000) - H.entropy_miller_madow(f, 10_000)) < 1e-12
    assert abs(K.entropy_auto(f, 1e-4) - H.entropy(f, 1e-4)) < 1e-12


@pytest.mark.parametrize("which", ["_h_auto", "_mm_auto"])
@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(which, scenario):
    """Check that sweep runs in every placement."""
    a = getattr(K, which)
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_BINS) + 1
