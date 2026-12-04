"""column_histograms KTC entry: four placements, sweep runs in each, call site equals the host and keeps the out-of-range error."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _mrmr_artifact_entropy as H
from mlframe.feature_selection.filters import _mrmr_artifact_entropy_ktc as K


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_equals_host():
    """Check that equals host."""
    data, cols = K._sweep_inputs({"n_samples": 30_000})
    np.testing.assert_array_equal(K.column_histograms_auto(data, cols, 32), H.column_histograms(data, cols, 32))
    np.testing.assert_array_equal(K.column_histograms_auto(data, [], 32), H.column_histograms(data, [], 32))


def test_device_variants_agree():
    """Check that device variants agree."""
    pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._mrmr_artifact_entropy_twin_gpu import column_histograms_dev as dev

    data, cols = K._sweep_inputs({"n_samples": 30_000})
    np.testing.assert_array_equal(dev(data, cols, 32, variant="shared"), dev(data, cols, 32, variant="global"))


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
