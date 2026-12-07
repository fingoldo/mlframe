"""small_power KTC entry: four placements, sweep runs in each, call site equals the multiply form."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _device_power_ktc as K
from mlframe.feature_selection.filters._device_power import small_power


def test_spec_registered_with_all_four_placements():
    """Check that spec registered with all four placements."""
    assert K._SPEC is not None
    assert tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("p", [2, 3, -1, -2, -3, 0.5])
def test_cupy_call_site_equals_reference(p):
    """Check that cupy call site equals reference."""
    cp = pytest.importorskip("cupy")
    (x,) = K._sweep_inputs({"n_samples": 5_000})
    xd = cp.asarray(np.abs(x) + 0.1)
    ref = np.power(cp.asnumpy(xd), p)
    np.testing.assert_allclose(cp.asnumpy(small_power(cp, xd, p)), ref, rtol=1e-4)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    tuner = F.host_device_sweep(K.__name__, K._sweep_host, K._sweep_device, rtol=1e-5, atol=1e-6, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
