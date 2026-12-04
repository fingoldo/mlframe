"""Diff-basis KTC entries: four placements, sweep runs in each, the call sites equal the numpy and per-degree references."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _orthogonal_diff_basis_fe as H
from mlframe.feature_selection.filters import _orthogonal_diff_basis_fe_ktc as K
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _evaluate_basis_column
from mlframe.feature_selection.filters.hermite_fe.shared import POLY_BASES

_ENTRIES = {"pair_diff": K._auto_diff, "poly": K._auto_poly, "nonpoly": K._auto_nonpoly}


def _numpy_pair_diff(x_a, x_b):
    """The numpy form the compiled pass replaced."""
    x_a = np.asarray(x_a, dtype=np.float64)
    x_b = np.asarray(x_b, dtype=np.float64)
    fa, fb = np.isfinite(x_a), np.isfinite(x_b)
    a_fill = float(np.mean(x_a[fa])) if fa.any() else 0.0
    b_fill = float(np.mean(x_b[fb])) if fb.any() else 0.0
    diff = np.where(fa, x_a, a_fill) - np.where(fb, x_b, b_fill)
    fd = np.isfinite(diff)
    if not fd.all():
        diff = np.where(fd, diff, float(np.nanmean(diff[fd])) if fd.any() else 0.0)
    return diff


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    for spec in (K._SPEC_DIFF, K._SPEC_POLY, K._SPEC_NONPOLY):
        assert spec is not None and tuple(spec.residencies) == F.SWEEP_PLACEMENTS


def test_pair_diff_equals_numpy_form():
    """Check that pair diff equals numpy form."""
    a, b = K._sweep_pair({"n_samples": 5_000})
    np.testing.assert_allclose(K.pair_diff_auto(a, b), _numpy_pair_diff(a, b), rtol=1e-9, atol=1e-12)


def test_pair_diff_all_non_finite_source():
    """Check that pair diff all non finite source."""
    a = np.full(50, np.nan)
    b = np.arange(50, dtype=np.float64)
    np.testing.assert_allclose(K.pair_diff_auto(a, b), _numpy_pair_diff(a, b), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("basis,degrees", [("hermite", (1, 2, 3)), ("legendre", (0, 2)), ("fourier", (1, 2, 3)), ("pade", (1, 2)), ("rbf", (1, 4))])
def test_batched_cells_equal_per_degree_reference(basis, degrees):
    """Check that batched cells equal per degree reference."""
    rng = np.random.default_rng(3)
    diff = rng.standard_normal(3_000)
    z, _ = POLY_BASES[basis]["fit"](diff)
    cells = K.batched_cells_auto(diff, z, basis, degrees)
    assert cells is not None and len(cells) == len(degrees)
    for d, got in zip(degrees, cells):
        want = _evaluate_basis_column(diff, basis, d)
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-8)


def test_degree_without_cell_is_not_batched():
    """Check that degree without cell is not batched."""
    diff = np.random.default_rng(4).standard_normal(500)
    z, _ = POLY_BASES["rbf"]["fit"](diff)
    assert K.batched_cells_auto(diff, z, "rbf", (1, 12)) is None
    assert K.batched_cells_auto(diff, z, "fourier", (0, 1)) is None


def test_enumerated_cells_equal_per_degree_path():
    """Check that enumerated cells equal per degree path."""
    rng = np.random.default_rng(5)
    a = rng.standard_normal(2_000)
    X = pd.DataFrame({"a": a, "b": a + 0.4 * rng.standard_normal(2_000)})
    cols, vals, meta = H._enumerate_diff_cells(X, [("a", "b")], (1, 2, 3), "hermite", np.float64)
    diff = _numpy_pair_diff(X["a"].to_numpy(), X["b"].to_numpy())
    assert len(cols) == 3
    for (_col, v, m), d in zip(zip(cols, vals, meta), (1, 2, 3)):
        want, params = _evaluate_basis_column(diff, "hermite", d, return_params=True)
        np.testing.assert_allclose(v, want, rtol=1e-9, atol=1e-12)
        assert m[2] == d and m[3] == dict(params)


@pytest.mark.parametrize("name", list(_ENTRIES))
@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(name, scenario):
    """Check that sweep runs in every placement."""
    a = _ENTRIES[name]
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-7, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
