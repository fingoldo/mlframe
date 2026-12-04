"""pointwise_mi KTC entry: four placements, sweep runs in each, call site and the stats built on it equal the host."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_gain_stats as H
from mlframe.feature_selection.filters import _fe_gain_stats_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_equals_host_and_paired_se_uses_it():
    """Check that equals host and paired se uses it."""
    c, y = K._sweep_inputs({"n_samples": 20_000})
    np.testing.assert_allclose(K.pointwise_mi_auto(c, 10, y, 2), H.pointwise_mi(c, 10, y, 2), rtol=1e-9, atol=1e-12)
    base = (c + 1) % 10
    assert np.isfinite(H.paired_gain_se(c, base, y, 2, 10))
    assert abs(H.plugin_mi_of_codes(c, 10, y, 2) - float(H.pointwise_mi(c, 10, y, 2).mean())) < 1e-9


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    tuner = F.host_device_sweep(K._auto._owner, K._auto._sweep_host, K._auto._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
