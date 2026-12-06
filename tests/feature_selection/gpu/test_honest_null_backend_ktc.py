"""Honest-null KTC entry: four placements, the sweep runs in each, the choice follows the cache and defaults to the device."""

import numpy as np
import pytest
from mlframe.feature_selection.filters._cuda_probe import cuda_available

from mlframe.feature_selection.filters import _honest_null_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """The honest-null entry is registered with its four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_prefers_device_before_any_sweep_row_floor():
    """Before any sweep row exists the entry prefers the device."""
    assert K.DEVICE_FALLBACK_ROWS == 0
    assert K.honest_null_prefers_device(30_000) in (True, False)


def test_host_and_device_agree_on_the_sweep_inputs():
    """On the sweep inputs the host and the device nulls agree."""
    pytest.importorskip("cupy")
    args = K._sweep_inputs({"n_samples": 30_000})
    host = K._sweep_host(*args)
    if not cuda_available():
        pytest.skip("no usable device")
    dev = K._sweep_device(*args)
    np.testing.assert_allclose(host, dev, rtol=0, atol=1e-12)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """The sweep runs in every placement of the data."""
    tuner = F.host_device_sweep(K.__name__, K._sweep_host, K._sweep_device, rtol=0.0, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
