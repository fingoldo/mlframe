"""Fused OOS honest-null KTC entry: registered, the host side accepts the array-wrapped scalars of the sweep, host and device levels agree, the sweep runs in every placement."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _mdlp_oos_honest_null_ktc as K


def test_entry_is_registered():
    """The tuner entry exists and its choice function answers a bool."""
    assert K._SPEC is not None
    assert K.fused_null_chosen(5_000) in (True, False)


def test_host_side_accepts_scalars_wrapped_as_zero_dim_arrays():
    """The sweep hands every argument over as an array; a 0-d seed must stay a scalar for the njit kernel."""
    args = K._sweep_inputs({"n_samples": 2_000})
    wrapped = tuple(np.asarray(a) for a in args)
    level = K._host(*wrapped)
    assert level.shape == (4,)
    assert np.isfinite(level).all()


def test_host_and_device_levels_agree_on_the_sweep_inputs():
    """Per-column null levels of the two sides differ only by the sampling noise of the permutations."""
    pytest.importorskip("cupy")
    args = K._sweep_inputs({"n_samples": 2_000})
    host = K._host(*(np.asarray(a) for a in args))
    dev = K._dev(*args)
    if dev is None:
        pytest.skip("no usable device")
    np.testing.assert_allclose(dev, host, rtol=0.25, atol=1e-3)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """The sweep runs in every placement of the data."""
    pytest.importorskip("cupy")
    tuner = F.host_device_sweep(K.__name__, K._host, K._dev, rtol=0.25, atol=1e-3, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) >= 1
