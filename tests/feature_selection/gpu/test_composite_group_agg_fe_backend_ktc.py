"""Composite-group residuals KTC entry: four placements, sweep runs in each, the call site equals the serial host kernel."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _composite_group_agg_fe_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from tests.feature_selection.gpu._ktc_oracles import _composite_residuals_kernel


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_call_site_equals_serial_host_kernel(dtype):
    """Check that call site equals serial host kernel."""
    x, inv, mu, sd, dn = K._sweep_inputs({"n_samples": 5_000})
    x = x.astype(dtype)
    x[7] = np.inf
    z, r = K.composite_residuals_auto(x, inv, mu, sd, dn)
    zw, rw = np.empty(x.shape[0], dtype=dtype), np.empty(x.shape[0], dtype=dtype)
    _composite_residuals_kernel(x, inv.astype(np.int64), mu, sd, dn, zw, rw)
    assert z.dtype == dtype and r.dtype == dtype
    np.testing.assert_allclose(z, zw, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(r, rw, rtol=1e-6, atol=1e-6)
    assert z[7] == 0.0 and (r[inv == 0] == 1.0).all()


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
