"""average_ranks_many KTC entry: four placements, sweep runs in each, call site equals the host ranks (ties share the mean rank)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _eng_dedup_batch_corr_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_equals_host_and_pandas():
    """Check that equals host and pandas."""
    import pandas as pd

    (m,) = K._sweep_inputs({"n_samples": 5_000})
    cols = [np.ascontiguousarray(m[:, j]) for j in range(m.shape[1])]
    got = K.average_ranks_auto(cols)
    np.testing.assert_array_equal(got, K._host(m))
    np.testing.assert_array_equal(got[0], pd.Series(cols[0]).rank(method="average").to_numpy())


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
