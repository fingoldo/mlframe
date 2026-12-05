"""The order-statistics KTC entry is registered with all four data placements, and its sweep returns a verdict per row count in each."""

import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _target_encoding_order_stats_ktc as K

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not cp.cuda.is_available(), reason="no usable CUDA device")


def test_spec_registered_with_all_four_placements():
    """Check that spec registered with all four placements."""
    assert K._SPEC is not None
    assert tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS
    assert set(F.SWEEP_PLACEMENTS) == {("host", "host"), ("host", "device"), ("device", "host"), ("device", "device")}


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    tuner = F.host_device_sweep(K.__name__, K._sweep_host, K._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    regions = tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])
    assert len(regions) == len(K._SWEEP_ROWS) + 1
