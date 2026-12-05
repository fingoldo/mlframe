"""The class-MI kernel-tuning entry is registered with the four placements, its sweep runs in each, and the call site returns the host value."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters.info_theory import _class_mi_kernels_ktc as K
from mlframe.feature_selection.filters.info_theory import _class_mi_kernels as H


def test_spec_registered_with_all_four_placements():
    """Check that spec registered with all four placements."""
    assert K._SPEC is not None
    assert tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("n", [10_000, 100_000])
def test_dispatch_equals_host_value(n):
    """Check that dispatch equals host value."""
    args = K._sweep_inputs({"n_samples": n})
    got = K.compute_mi_from_classes_auto(*args)
    ref = H.compute_mi_from_classes(*args)
    assert abs(got - ref) <= 1e-12


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    tuner = F.host_device_sweep(K.__name__, K._sweep_host, K._sweep_device, rtol=1e-12, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1


def test_weighted_class_freqs_registered_and_equal():
    """Check that weighted class freqs registered and equal."""
    assert K._WCF_SPEC is not None and tuple(K._WCF_SPEC.residencies) == F.SWEEP_PLACEMENTS
    cl, w = K._wcf_inputs({"n_samples": 20_000})
    np.testing.assert_allclose(K.weighted_class_freqs_auto(cl, w, 32), H.weighted_class_freqs(cl, w, 32), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_weighted_class_freqs_sweep_runs_in_every_placement(scenario):
    """Check that weighted class freqs sweep runs in every placement."""
    a = K._wcf_auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._WCF_ROWS) + 1
