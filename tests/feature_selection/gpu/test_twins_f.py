"""Twin-vs-host parity for the GPU twins of the set-F feature-selection host modules."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cupy")

from mlframe.feature_selection.filters._orthogonal_univariate_fe import _evaluate_basis_column
from mlframe.feature_selection.filters.bases import _fourier_fit, _pade_fit, _rbf_fit, _sigmoid_fit
from mlframe.feature_selection.filters.hermite_fe.shared import POLY_BASES
from mlframe.feature_selection.filters._orthogonal_diff_basis_fe import _diff_col_name, _enumerate_diff_cells
from mlframe.feature_selection.filters._orthogonal_diff_basis_fe_twin_gpu import (
    BASIS_CODE,
    NONPOLY_KIND,
    affine_params,
    diff_basis_cells_dev,
    nonpoly_cells_dev,
    pair_diff_dev,
)

_DEGREES = (1, 2, 3, 5)
_POLY = sorted(BASIS_CODE)
_NONPOLY_FIT = {"fourier": _fourier_fit, "rbf": _rbf_fit, "sigmoid": _sigmoid_fit, "pade": _pade_fit}


def _tol(real):
    """Return the ``(abs, rel)`` tolerance pair for a float type: 1e-9 for double, 1e-3 for float."""
    return (1e-9, 1e-9) if real == "double" else (1e-3, 1e-3)


def _nonpoly_ref_and_twin(diff_h, basis):
    """Reference cells (``eval_basis_cell`` on the column's own fit, the reference of the existing device module's test), the pade pole mask, and the
    device cells of ``hermite_fe._nonpoly_cells_gpu.nonpoly_block_gpu`` for the same column."""
    import cupy as cp

    from mlframe.feature_selection.filters.hermite_fe._nonpoly_cells import eval_basis_cell

    cells, index = nonpoly_cells_dev(cp.asarray(np.asarray(diff_h, dtype=np.float64)).reshape(-1, 1), basis, list(_DEGREES))
    twin_cells = cp.asnumpy(cells).astype(np.float64)
    z, params = POLY_BASES[basis]["fit"](diff_h)
    zz = np.asarray(z, dtype=np.float64)
    ref, mask, twin = {}, {}, {}
    for d in _DEGREES:
        ref[d] = eval_basis_cell(basis, z, d, params)
        mask[d] = np.abs(1.0 + zz**d) > 0.2 if basis == "pade" else np.ones(zz.shape[0], dtype=bool)
        twin[d] = twin_cells[:, index.index((0, d))]
    return ref, mask, twin

def _host_cells_and_twin(xa, xb, basis, real):
    """Host ``_enumerate_diff_cells`` for the pair (a, b) and the twin chain for the same pair; returns the host cells and the twin cells per degree."""
    import cupy as cp

    import pandas as pd

    X = pd.DataFrame({"a": xa, "b": xb})
    cols, vals, _ = _enumerate_diff_cells(X, [("a", "b")], _DEGREES, basis, np.float64)
    host = {c: v for c, v in zip(cols, vals)}
    diff = pair_diff_dev(xa, xb, real=real)
    diff_h = cp.asnumpy(diff)
    if basis in BASIS_CODE:
        # the polynomial fit stays on the host and hands its domain z to the cell kernel
        z, _ = POLY_BASES[basis]["fit"](diff_h)
        twin = cp.asnumpy(diff_basis_cells_dev(z, _DEGREES, basis, real=real))
    else:
        ref, _mask, twin = _nonpoly_ref_and_twin(diff_h, basis)
        return ref, twin
    return {d: host[_diff_col_name("a", "b", basis, d)] for d in _DEGREES}, {d: twin[k] for k, d in enumerate(_DEGREES)}


@pytest.mark.parametrize("basis", _POLY)
@pytest.mark.parametrize("real", ["double", "float"])
def test_poly_cells_match_host(basis, real):
    """The polynomial cells on the host fit's domain match ``_evaluate_basis_column``."""
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(20261203)
    diff = rng.normal(size=400) - rng.normal(size=400)
    z, _ = POLY_BASES[basis]["fit"](diff)
    out = cp.asnumpy(diff_basis_cells_dev(z, _DEGREES, basis, real=real))
    rtol, atol = _tol(real)
    for k, d in enumerate(_DEGREES):
        host = _evaluate_basis_column(diff, basis, d)
        np.testing.assert_allclose(out[k], host, rtol=rtol, atol=atol, err_msg=f"{basis} degree {d} ({real})")


@pytest.mark.parametrize("basis", sorted(NONPOLY_KIND))
@pytest.mark.parametrize("real", ["double", "float"])
def test_nonpoly_cells_match_host(basis, real):
    """The fourier, rbf, sigmoid and pade cells on the affine domain match ``_evaluate_basis_column``."""
    pytest.importorskip("cupy")
    rng = np.random.default_rng(7)
    diff = rng.normal(size=400) - rng.normal(size=400)
    pytest.importorskip("cupy")
    ref, mask, twin = _nonpoly_ref_and_twin(diff, basis)
    rtol, atol = (1e-9, 1e-9) if basis == "fourier" else (1e-4, 1e-5)
    for d in _DEGREES:
        np.testing.assert_allclose(twin[d][mask[d]], ref[d][mask[d]], rtol=rtol, atol=atol, err_msg=f"{basis} degree {d} ({real})")


@pytest.mark.parametrize("basis", sorted(BASIS_CODE) + sorted(NONPOLY_KIND))
@pytest.mark.parametrize("real", ["double", "float"])
def test_pair_diff_and_cells_match_enumerate_host(basis, real):
    """Pair difference with NaN-filled sources, then the cells, against ``_enumerate_diff_cells`` (the host reference of the construction)."""
    pytest.importorskip("cupy")
    rng = np.random.default_rng(11)
    xa = rng.normal(size=300)
    xb = rng.normal(size=300)
    xa[::17] = np.nan
    xb[5::23] = np.nan
    host, twin = _host_cells_and_twin(xa, xb, basis, real)
    if basis in NONPOLY_KIND:
        # the non-polynomial cells: the existing device module's tolerance, and the pade pole mask of its own test
        diff_h = np.asarray(pair_diff_dev(xa, xb, real=real).get(), dtype=np.float64)
        z, _ = POLY_BASES[basis]["fit"](diff_h)
        zz = np.asarray(z, dtype=np.float64)
        rtol, atol = (1e-9, 1e-9) if (basis == "fourier" and real == "double") else (1e-4, 1e-5)
        for d in _DEGREES:
            mask = np.abs(1.0 + zz**d) > 0.2 if basis == "pade" else np.ones(zz.shape[0], dtype=bool)
            np.testing.assert_allclose(twin[d][mask], host[d][mask], rtol=rtol, atol=atol, err_msg=f"{basis} degree {d} ({real})")
        return
    rtol, atol = _tol(real)
    for d in _DEGREES:
        np.testing.assert_allclose(twin[d], host[d], rtol=rtol, atol=atol, err_msg=f"{basis} degree {d} ({real})")


def test_unsupported_basis_refused():
    """The device diff-basis helper raises ``ValueError`` for an unsupported basis (``fourier``), and so does ``affine_params`` (``hermite``)."""
    pytest.importorskip("cupy")
    with pytest.raises(ValueError):
        diff_basis_cells_dev(np.zeros(4), (1,), "fourier")
    with pytest.raises(ValueError):
        affine_params("hermite", {})
