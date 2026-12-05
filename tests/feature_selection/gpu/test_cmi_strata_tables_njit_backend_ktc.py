"""Stratum margins KTC entry: four placements, sweep runs in each, the call site equals the numpy oracle and the null object builds."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _cmi_strata_tables_njit_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._cmi_strata_tables_njit import StratifiedNull


def _numpy_margins(x, y, s, n_s, n_x, n_y):
    """The numpy scatter-add form kept as the oracle."""
    row_m = np.zeros((n_s, n_x), dtype=np.int64)
    col_m = np.zeros((n_s, n_y), dtype=np.int64)
    np.add.at(row_m, (s, x), 1)
    np.add.at(col_m, (s, y), 1)
    return row_m, col_m


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_numpy_oracle():
    """Check that call site equals numpy oracle."""
    x, y, s, n_s, n_x, n_y = K._sweep_inputs({"n_samples": 5_000})
    row_m, col_m = K.stratum_margins_auto(x, y, s, n_s, n_x, n_y)
    want_r, want_c = _numpy_margins(x, y, s, n_s, n_x, n_y)
    np.testing.assert_array_equal(row_m, want_r)
    np.testing.assert_array_equal(col_m, want_c)


def test_stratified_null_builds_from_dispatcher():
    """Check that stratified null builds from dispatcher."""
    x, y, s, _, _, _ = K._sweep_inputs({"n_samples": 3_000})
    null = StratifiedNull(x, y, s, min_rows=2)
    assert null.n == 3_000 and null.n_active > 0


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
