"""Plug-in CMI KTC entry: four placements, sweep runs in each, the call site equals the host njit function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _cmi_perm_stop_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._cmi_perm_stop import _cmi_plugin_njit


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    x, y, z, kx, ky, kz = K._sweep_inputs({"n_samples": 500})
    assert K.cmi_plugin_auto(x, y, z, kx, ky, kz) == pytest.approx(float(_cmi_plugin_njit(x, y, z, kx, ky, kz)), rel=1e-9, abs=1e-12)


def test_empty_input_gives_zero():
    """Check that empty input gives zero."""
    e = np.zeros(0, dtype=np.int64)
    assert K.cmi_plugin_auto(e, e, e, 2, 2, 2) == 0.0


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
