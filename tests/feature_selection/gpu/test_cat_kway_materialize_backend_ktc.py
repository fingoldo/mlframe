"""Joint-code lookup scatter KTC entry: four placements, sweep runs in each, the call site equals the numpy oracle."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _cat_kway_materialize_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._cat_kway_materialize import _scatter_factorize_lookup


def _numpy_lookup(f, ia, ib, na, nb, cls):
    """The numpy fancy-index form kept as the oracle."""
    lookup = np.full(na * nb, -1, dtype=np.int64)
    lookup[f[:, ia].astype(np.int64) + f[:, ib].astype(np.int64) * na] = cls
    return lookup


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_numpy_oracle_and_host():
    """Check that call site equals numpy oracle and host."""
    f, ia, ib, na, nb, cls = K._sweep_inputs({"n_samples": 5_000})
    got = K.scatter_factorize_lookup_auto(f, ia, ib, na, nb, cls)
    np.testing.assert_array_equal(got, _numpy_lookup(f, ia, ib, na, nb, cls))
    np.testing.assert_array_equal(got, _scatter_factorize_lookup(f, ia, ib, na, nb, cls))


def test_unseen_codes_stay_minus_one():
    """Check that unseen codes stay minus one."""
    f = np.zeros((10, 3), dtype=np.int32)
    got = K.scatter_factorize_lookup_auto(f, 0, 1, 4, 4, np.arange(10, dtype=np.int64))
    assert got[0] == 9 and (got[1:] == -1).all()


def test_out_of_range_code_raises():
    """Check that out of range code raises."""
    f = np.full((10, 3), 5, dtype=np.int32)
    with pytest.raises(ValueError):
        K.scatter_factorize_lookup_auto(f, 0, 1, 4, 4, np.zeros(10, dtype=np.int64))


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
