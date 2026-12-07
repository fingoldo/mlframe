"""Binary-transform KTC entry: four placements, sweep runs in each, the call sites equal the host forms."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _mi_greedy_fe_ktc as K
from mlframe.feature_selection.filters._mi_greedy_fe import BINARY_TRANSFORMS, _materialise_candidate, apply_mi_greedy_transform


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("name", sorted(BINARY_TRANSFORMS))
def test_call_site_equals_host_form(name):
    """Check that call site equals host form."""
    a, b, _ = K._sweep_inputs({"n_samples": 3_000})
    np.testing.assert_allclose(K.binary_transform_auto(a, b, name), BINARY_TRANSFORMS[name](a, b), rtol=1e-4, atol=1e-5)


def test_materialise_and_replay_agree():
    """Check that materialise and replay agree."""
    a, b, _ = K._sweep_inputs({"n_samples": 2_000})
    X = pd.DataFrame({"a": a, "b": b})
    col = _materialise_candidate(X, ("a", "b"), "div")
    np.testing.assert_allclose(col, apply_mi_greedy_transform("div", (a, b)), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-4, atol=1e-5, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
