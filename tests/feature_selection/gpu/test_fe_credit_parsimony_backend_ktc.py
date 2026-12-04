"""Out-of-fold squared error KTC entry: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_credit_parsimony_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._fe_credit_parsimony import eliminate, oof_squared_error


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    design, y, folds = K._sweep_inputs({"n_samples": 3_000})
    np.testing.assert_allclose(K.oof_squared_error_auto(design, y, folds), oof_squared_error(design, y, folds), rtol=1e-6, atol=1e-9)


def test_eliminate_drops_pure_noise_column():
    """Check that eliminate drops pure noise column."""
    rng = np.random.default_rng(3)
    n = 2_000
    a = rng.standard_normal(n)
    cols = np.column_stack([a, rng.standard_normal(n)])
    assert eliminate(cols, 2.0 * a + 0.01 * rng.standard_normal(n), [1]) == [1]


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-6, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
