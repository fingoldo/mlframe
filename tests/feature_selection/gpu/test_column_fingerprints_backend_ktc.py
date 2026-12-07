"""Column-fingerprint KTC entry: four placements, sweep runs in each, the call site returns the host fingerprints bit for bit."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _column_fingerprints_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._numba_utils_root_decision import column_fingerprints as host


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
def test_equals_host_bit_for_bit(dtype):
    """Check that equals host bit for bit."""
    (bits,) = K._sweep_inputs({"n_samples": 3_000})
    bits = bits.astype(dtype)
    assert np.array_equal(K.column_fingerprints_auto(bits), host(bits))


def test_device_twin_equals_host_on_device_array():
    """Check that device twin equals host on device array."""
    cp = pytest.importorskip("cupy")
    (bits,) = K._sweep_inputs({"n_samples": 2_000})
    assert np.array_equal(K._dev_fn(cp.asarray(bits)), host(bits))


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
