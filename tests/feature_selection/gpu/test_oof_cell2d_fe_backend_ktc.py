"""2-D cell index KTC entry: four placements, sweep runs in each, the njit host equals the numpy oracle and the call sites equal the host."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _oof_cell2d_fe_ktc as K
from mlframe.feature_selection.filters._oof_cell2d_fe import _cells, fit_oof_cell2d


def _numpy_cells(a, b, ea, eb):
    """The numpy form of ``_cells`` kept as the oracle of the njit host."""
    nb = len(eb) + 1
    ia = np.searchsorted(ea, np.where(np.isfinite(a), a, 0.0), side="right")
    ib = np.searchsorted(eb, np.where(np.isfinite(b), b, 0.0), side="right")
    return np.where(np.isfinite(a) & np.isfinite(b), ia * nb + ib, -1), np.int64((len(ea) + 1) * nb)


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("dtype", [np.float32, np.float64])  # Intentional float64: the strict criterion dtype is one of the two host inputs
def test_njit_host_equals_numpy_oracle(dtype):
    """Check that njit host equals numpy oracle."""
    a, b, ea, eb = (v.astype(dtype) if v.dtype.kind == "f" else v for v in K._sweep_inputs({"n_samples": 5_000}))
    cell, n_cells = _cells(a, b, ea, eb)
    want, want_n = _numpy_cells(a, b, ea, eb)
    np.testing.assert_array_equal(cell, want)
    assert n_cells == want_n


def test_empty_edges_give_single_cell_per_axis():
    """Check that empty edges give single cell per axis."""
    a = np.array([0.5, np.nan, 2.0])
    cell, n_cells = _cells(a, a, np.empty(0), np.empty(0))
    np.testing.assert_array_equal(cell, [0, -1, 0])
    assert n_cells == 1


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    a, b, ea, eb = K._sweep_inputs({"n_samples": 4_000})
    cell, n_cells = K.cells_auto(a, b, ea, eb)
    want, want_n = _numpy_cells(a, b, ea, eb)
    np.testing.assert_array_equal(cell, want)
    assert n_cells == want_n


def test_fit_uses_dispatcher_cells():
    """Check that fit uses dispatcher cells."""
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(2_000), rng.standard_normal(2_000)
    fit = fit_oof_cell2d(a, b, np.clip(0.5 + 0.2 * a * b, 0.0, 1.0))
    assert fit["oof"].shape == (2_000,)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
