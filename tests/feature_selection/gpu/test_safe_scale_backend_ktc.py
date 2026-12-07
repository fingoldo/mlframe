"""The standardise kernel-tuning entry is registered with the four placements, its sweep runs in each, and the call site equals the host value."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _safe_scale as H
from mlframe.feature_selection.filters import _safe_scale_ktc as K


def test_spec_registered_with_all_four_placements():
    """Check that spec registered with all four placements."""
    assert K._SPEC is not None
    assert tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("n", [1_000, 50_000])
def test_dispatch_equals_host_value(n):
    """Check that dispatch equals host value."""
    (x,) = K._sweep_inputs({"n_samples": n})
    np.testing.assert_allclose(K.standardise_auto(x), H.standardise(x), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(K.standardise_auto(x[:, 0]), H.standardise(x[:, 0]), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    tuner = F.host_device_sweep(K.__name__, K._sweep_host, K._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1


def test_fused_host_equals_numpy_form_with_constant_and_nan_free_columns():
    """Check that fused host equals numpy form with constant and nan free columns."""
    import numpy as np
    from mlframe.feature_selection.filters import _safe_scale_ktc as K
    from mlframe.feature_selection.filters._safe_scale import standardise

    (x,) = K._sweep_inputs({"n_samples": 5_000})
    x[:, 5] = 0.0
    x[:, 6] *= 1e9
    np.testing.assert_allclose(K._host_fast(x), standardise(x), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(K._host_fast(x[:, 0]), standardise(x[:, 0]), rtol=1e-9, atol=1e-12)
