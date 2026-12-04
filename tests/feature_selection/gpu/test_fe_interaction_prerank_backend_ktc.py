"""Column-|corr| KTC entry of the interaction pre-rank: four placements, sweep runs in each, the call site equals the host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_interaction_prerank_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._fe_interaction_prerank import _abs_col_corr


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function_in_double_and_single():
    """Check that call site equals host function in double and single."""
    M, v, _ = K._sweep_inputs({"n_samples": 3_000})
    np.testing.assert_allclose(K.abs_col_corr_auto(M, v), _abs_col_corr(M, v), rtol=1e-7, atol=1e-9)
    M32, v32 = M.astype(np.float32), v.astype(np.float32)
    np.testing.assert_allclose(K.abs_col_corr_auto(M32, v32), _abs_col_corr(M32, v32), rtol=1e-3, atol=1e-4)


def test_constant_column_scores_zero_and_mixed_types_run():
    """Check that constant column scores zero and mixed types run."""
    M, v, _ = K._sweep_inputs({"n_samples": 1_000})
    assert K.abs_col_corr_auto(M, v)[-1] == 0.0
    got = K.abs_col_corr_auto(M.astype(np.float32), (v > 0).astype(np.float64))
    np.testing.assert_allclose(got, _abs_col_corr(M.astype(np.float32), (v > 0).astype(np.float64)), rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-7, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
