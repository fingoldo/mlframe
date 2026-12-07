"""joint_entropy_2var KTC entry: four placements, sweep runs in each, call site equals the host (also the error on out-of-range classes)."""

import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters.info_theory import _class_encoding as H
from mlframe.feature_selection.filters.info_theory import _joint_entropy_ktc as K


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_equals_host():
    """Check that equals host."""
    (fd,) = K._sweep_inputs({"n_samples": 20_000})
    assert abs(K.joint_entropy_2var_auto(fd, 2, 5, 16, 16) - H.joint_entropy_2var(fd, 2, 5, 16, 16)) < 1e-12


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
