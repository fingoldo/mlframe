"""Column-entry KTC specs (unit_interval, robust_scaled): four placements, sweep runs in each, call site equals the host value."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _safe_scale as SH
from mlframe.feature_selection.filters import _safe_scale_ktc as SK
from mlframe.feature_selection.filters import _unary_credit_stats as UH
from mlframe.feature_selection.filters import _unary_credit_stats_ktc as UK

def spec_owner(auto):
    """Spec owner."""
    return auto._owner


CASES = [
    (SK._UNIT_SPEC, SK.unit_interval_auto, SH.unit_interval, SK._unit_inputs, SK._SWEEP_ROWS),
    (UK._SPEC, UK.robust_scaled_auto, UH.robust_scaled, UK._sweep_inputs, UK._SWEEP_ROWS),
]


@pytest.mark.parametrize("spec,auto,host,inputs,rows", CASES)
def test_registered_and_equal_to_host(spec, auto, host, inputs, rows):
    """Check that registered and equal to host."""
    assert spec is not None and tuple(spec.residencies) == F.SWEEP_PLACEMENTS
    (x,) = inputs({"n_samples": 5_000})
    np.testing.assert_allclose(auto(x), np.asarray(host(x)), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("spec,auto,host,inputs,rows", CASES)
@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(spec, auto, host, inputs, rows, scenario):
    """Check that sweep runs in every placement."""
    tuner = F.host_device_sweep(spec_owner(auto), auto._sweep_host, auto._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(rows) + 1


def test_robust_scaled_fused_host_equals_numpy_form():
    """Check that robust scaled fused host equals numpy form."""
    import numpy as np
    from mlframe.feature_selection.filters import _unary_credit_stats_ktc as K

    rng = np.random.default_rng(1)
    for n in (9, 10, 1001, 1000, 50_000):
        x = rng.standard_normal(n) * 3 + 1
        np.testing.assert_allclose(K._host(x), K._host_numpy(x), atol=1e-12)
    ties = np.round(rng.standard_normal(5_000), 0)
    np.testing.assert_allclose(K._host(ties), K._host_numpy(ties), atol=1e-12)
