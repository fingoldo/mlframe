"""PID pair-MI KTC entry: four placements, sweep runs in each, the call site equals the host kernel."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _pid_decomposition_ktc as K
from mlframe.feature_selection.filters._pid_decomposition import _mi_x_pair_y_njit, pid_decomposition


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_kernel():
    """Check that call site equals host kernel."""
    flat, k1, k2, ky = K._sweep_inputs({"n_samples": 2_000})
    joint = flat.reshape(k1, k2, ky)
    assert K.mi_x_pair_y_auto(joint) == pytest.approx(float(_mi_x_pair_y_njit(joint)), abs=1e-10)


def test_empty_cells_and_non_contiguous_tensor():
    """Check that empty cells and non contiguous tensor."""
    joint = np.zeros((3, 4, 2))
    joint[0, 0, 0] = 5.0
    joint[2, 3, 1] = 7.0
    for j in (joint, np.asfortranarray(joint)):
        assert K.mi_x_pair_y_auto(j) == pytest.approx(float(_mi_x_pair_y_njit(np.ascontiguousarray(j))), abs=1e-10)


def test_pid_decomposition_runs_through_the_call_site():
    """Check that pid decomposition runs through the call site."""
    rng = np.random.default_rng(1)
    x1 = rng.integers(0, 3, 2_000)
    x2 = rng.integers(0, 3, 2_000)
    y = (x1 + x2) % 3
    out = pid_decomposition(x1, x2, y, 3, 3, 3)
    assert np.isfinite(out["synergistic"]) and out["synergistic"] > 0.1


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
