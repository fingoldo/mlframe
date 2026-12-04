"""min-max replay KTC entry: four placements, sweep runs in each, the replay call equals the host."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters.hermite_fe import _minmax_replay as H
from mlframe.feature_selection.filters.hermite_fe._minmax_replay import _crit_np_dtype, guarded_scale
from mlframe.feature_selection.filters.hermite_fe import _minmax_replay_ktc as K


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("clip", [None, 0.9])
def test_replay_equals_host(clip):
    """Check that replay equals host."""
    (x,) = K._sweep_inputs({"n_samples": 20_000})
    params = {"lo": 0.5, "hi": 9.5, **({} if clip is None else {"clip": clip})}
    xf = np.ascontiguousarray(x, dtype=_crit_np_dtype())
    span = float(guarded_scale(9.5 - 0.5, 9.5))
    ref = H._apply_minmax_njit_serial(xf, 0.5, span, clip is not None, float(clip or 0.0))
    np.testing.assert_array_equal(np.asarray(H._apply_minmax(x, params)), ref)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
