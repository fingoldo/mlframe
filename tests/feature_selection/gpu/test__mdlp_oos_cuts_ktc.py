"""The held-out MDLP cut-search KTC entry: registered with the four placements, its device and CPU sides agree on the sweep data, and the sweep runs in every placement."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _mdlp_oos_cuts_ktc as K

cp = pytest.importorskip("cupy")
from tests.feature_selection.gpu._gpu_support import has_device

pytestmark = pytest.mark.skipif(not has_device(cp), reason="no usable CUDA device")


def test_spec_registered():
    """The tuner entry of the cut search is registered."""
    assert K._SPEC is not None
    assert tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("n", K._SWEEP_ROWS[:2])
def test_device_equals_cpu_on_sweep_data(n):
    """On the sweep inputs the device cuts equal the host cuts."""
    x, y, order = K._sweep_inputs({"n_samples": n})
    assert order.shape == (n,)
    np.testing.assert_array_equal(K._sweep_device(x, y, order), K._sweep_host(x, y, order))


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """The sweep runs in every placement of the data."""
    tuner = F.host_device_sweep(K.__name__, K._sweep_host, K._sweep_device, rtol=1e-12, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
