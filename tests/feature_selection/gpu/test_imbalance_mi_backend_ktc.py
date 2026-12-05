"""Class-balanced MI KTC entry: four placements, sweep runs in each, the call site equals the njit kernel."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _imbalance_mi_ktc as K
from mlframe.feature_selection.filters._orthogonal_univariate_fe._imbalance_mi import _class_balanced_mi_batch_njit


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_njit_kernel():
    """Check that call site equals njit kernel."""
    X, y, w, nb = K._sweep_inputs({"n_samples": 4_000})
    np.testing.assert_allclose(K.class_balanced_mi_auto(X, y, w, nb), _class_balanced_mi_batch_njit(X, y, w, nb), rtol=1e-7, atol=1e-9)


def test_informative_columns_outscore_noise_and_float32_input_is_taken():
    """Check that informative columns outscore noise and float32 input is taken."""
    X, y, w, nb = K._sweep_inputs({"n_samples": 4_000})
    mi = K.class_balanced_mi_auto(X.astype(np.float32), y, w, nb)
    assert mi[0] > mi[-1] and mi.shape == (X.shape[1],)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-7, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
