"""``host_device_sweep`` sweeps a host-versus-device kernel in every placement of the data (host/host, device/host, device/device) by itself: the tuner carries the placements for ``kernel_tuner``, the host callable always
gets host arrays, the device callable gets device arrays in the device scenarios (host copies when it cannot take them) and the results are put on the side the scenario names.
"""

import sys
import types

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as K

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not cp.cuda.is_available(), reason="no usable CUDA device")


def _module(name, host_seen, device_seen, device_takes_cupy=True):
    """A module with a tiny sweep: inputs one float32 vector; both kernels return its sum; they record what they were handed."""
    mod = types.ModuleType(name)
    mod._SWEEP_ROWS = [2000, 4000]
    mod._sweep_inputs = lambda dims: (np.arange(int(dims["n_samples"]), dtype=np.float32) % 7,)

    def host(x):
        """The host kernel: needs a numpy array."""
        host_seen.append(type(x).__module__.split(".")[0])
        return np.asarray([float(np.asarray(x).sum())])

    def device(x):
        """The device kernel: a cupy reduction; optionally refuses device arrays."""
        device_seen.append(type(x).__module__.split(".")[0])
        if not device_takes_cupy and not isinstance(x, np.ndarray):
            raise TypeError("host arrays only")
        return cp.asarray(x).sum().reshape(1)

    mod._host, mod._device = host, device
    sys.modules[name] = mod
    return mod


def test_the_tuner_carries_the_three_placements_for_the_entry():
    """``kernel_tuner`` reads them from the tuner (``residencies``)."""
    host_seen, device_seen = [], []
    mod = _module("ktc_placements_probe_a", host_seen, device_seen)
    tuner = K.host_device_sweep(mod.__name__, mod._host, mod._device, repeats=1)
    assert tuple(tuner.residencies) == K.SWEEP_PLACEMENTS


@pytest.mark.parametrize("scenario", K.SWEEP_PLACEMENTS)
def test_every_placement_runs_and_the_kernels_get_the_arrays_of_their_side(scenario):
    """Host kernel: numpy in every scenario; device kernel: cupy (module of the array class) when the inputs live on the device, numpy otherwise; the sweep returns a verdict for every row count."""
    host_seen, device_seen = [], []
    mod = _module("ktc_placements_probe_b_%s_%s" % scenario, host_seen, device_seen)
    tuner = K.host_device_sweep(mod.__name__, mod._host, mod._device, repeats=1)
    regions = tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])
    assert len(regions) == len(mod._SWEEP_ROWS) + 1
    assert set(host_seen) == {"numpy"}
    if scenario[0] == "host":
        assert set(device_seen) == {"numpy"}
    else:
        assert "cupy" in device_seen, "the device kernel never saw a device array"


def test_a_device_kernel_that_refuses_device_arrays_is_retried_on_host_copies():
    """It must not make the sweep fail: the scenario then times the read-back too, which is the honest cost of that kernel on data that lives on the device."""
    host_seen, device_seen = [], []
    mod = _module("ktc_placements_probe_c", host_seen, device_seen, device_takes_cupy=False)
    tuner = K.host_device_sweep(mod.__name__, mod._host, mod._device, repeats=1)
    regions = tuner(data_in_residency="device", data_out_residency="host")
    assert len(regions) == len(mod._SWEEP_ROWS) + 1
    assert "numpy" in device_seen and "cupy" in device_seen
