"""Version 3 of the float32 non-polynomial cells (the per-cell scale precomputed, no shared staging): with double arithmetic the values of version 2 bit for bit; with the default float
arithmetic (``acc_dtype``) the same values to float32 rounding, and no further from the all-double cells than the double form near the pade poles."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _kernel_types as kt
from mlframe.feature_selection.filters.hermite_fe import _nonpoly_cells_gpu as npc


def _double_acc(monkeypatch):
    """Pin the cells' arithmetic to double (the strict criterion dtype)."""
    monkeypatch.setattr(kt, "acc_dtype", lambda real: np.float64)


def _matrix(n=4000, n_cols=7, seed=11):
    """Columns of varied scale and offset, the first constant (the degenerate rule of fourier and pade)."""
    rng = np.random.default_rng(seed)
    Mh = rng.standard_normal((n, n_cols)).astype(np.float32) * rng.uniform(0.1, 50.0, n_cols).astype(np.float32) + rng.uniform(-5, 5, n_cols).astype(np.float32)
    Mh[:, 0] = 3.0
    return cp.asarray(Mh)


def _cells(monkeypatch, M, basis, degrees, v2):
    """The cell block of ``M`` under version 2 (``v2``) or the default."""
    monkeypatch.setenv("MLFRAME_NONPOLY_V2", "1" if v2 else "0")
    monkeypatch.delenv("MLFRAME_NONPOLY_ACC64", raising=False)
    return npc.nonpoly_block_gpu(cp, M, basis, degrees)


@pytest.mark.parametrize("basis", ["fourier", "rbf", "sigmoid", "pade"])
@pytest.mark.parametrize("n_cols", [7, 200])  # 14 cells (version 2 staged them) and 400 cells (version 2 computed the scale per element)
def test_version_3_equals_version_2(monkeypatch, basis, n_cols):
    """Double arithmetic, each basis, below and above the 256 cells version 2 staged: the same cells, bit for bit."""
    _double_acc(monkeypatch)
    rng = np.random.default_rng(11)
    Mh = rng.standard_normal((4000, n_cols)).astype(np.float32) * rng.uniform(0.1, 50.0, n_cols).astype(np.float32) + rng.uniform(-5, 5, n_cols).astype(np.float32)
    Mh[:, 0] = 3.0  # a constant column: the degenerate rule (scale 0) of fourier and pade
    M = cp.asarray(Mh)
    ref, ref_cells = _cells(monkeypatch, M, basis, [1, 2, 3], v2=True)
    new, new_cells = _cells(monkeypatch, M, basis, [1, 2, 3], v2=False)
    assert new_cells == ref_cells
    assert bool(cp.all((new == ref) | (cp.isnan(new) & cp.isnan(ref))))


def test_the_default_float_module_is_version_3(monkeypatch):
    """With no switch set float32 values run version 3 in float arithmetic (in double under the strict criterion dtype), version 2 under ``MLFRAME_NONPOLY_V2=1``, version 1 under ``MLFRAME_NONPOLY_ACC64=1``; double values keep the double module."""
    monkeypatch.delenv("MLFRAME_NONPOLY_V2", raising=False)
    monkeypatch.delenv("MLFRAME_NONPOLY_ACC64", raising=False)
    assert npc._module_key(4) == "float_v3_accf" and npc._module_key(8) == "double"
    _double_acc(monkeypatch)
    assert npc._module_key(4) == "float_v3"
    monkeypatch.setenv("MLFRAME_NONPOLY_V2", "1")
    assert npc._module_key(4) == "float"
    monkeypatch.setenv("MLFRAME_NONPOLY_ACC64", "1")
    assert npc._module_key(4) == "float_acc64"


def test_the_scale_slot_holds_the_cell_scale():
    """``_fill_cell_scale`` writes version 2's ``cell_scale``: sqrt for rbf, the slope for sigmoid, the reciprocal for fourier / pade with 0 kept for a degenerate cell."""
    par = cp.asarray(np.array([[0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0]]))
    for basis, want in (("rbf", [2.0, 0.0, np.sqrt(0.5)]), ("sigmoid", [4.0, 0.0, 0.5]), ("pade", [0.25, 0.0, 2.0]), ("fourier", [0.25, 0.0, 2.0])):
        p = par.copy()
        npc._fill_cell_scale(cp, p, basis)
        assert cp.asnumpy(p[:, 2]).tolist() == want


@pytest.mark.parametrize("basis", ["fourier", "rbf", "sigmoid"])
def test_float_arithmetic_agrees_with_double_to_float32_rounding(monkeypatch, basis):
    """fourier / rbf / sigmoid, nine degrees, 200 columns: every float-arithmetic cell within 1e-5 of the double-arithmetic cell (measured at most 4.8e-6, the fourier phase)."""
    M = _matrix(n=8000, n_cols=200)
    degs = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    got = cp.asnumpy(npc.nonpoly_block_gpu(cp, M, basis, degs)[0]).astype(np.float64)
    _double_acc(monkeypatch)
    ref = cp.asnumpy(npc.nonpoly_block_gpu(cp, M, basis, degs)[0]).astype(np.float64)
    assert float(np.abs(got - ref).max()) <= 1e-5


def test_float_pade_is_no_further_from_double_cells_than_the_double_form(monkeypatch):
    """pade near its poles amplifies a one-ulp change of ``z``, computed in float by both forms: against the all-double cells (version 1) the float form's error and the |corr| it gives
    with a target are those of the double-arithmetic form."""
    M = _matrix(n=8000, n_cols=60)
    degs = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    y = np.random.default_rng(3).standard_normal(8000)

    def corr(B):
        """|corr| of every cell with ``y``."""
        Bc = B - B.mean(0)
        yc = y - y.mean()
        return np.abs(Bc.T @ yc) / np.sqrt((Bc * Bc).sum(0) * (yc @ yc) + 1e-300)

    monkeypatch.setenv("MLFRAME_NONPOLY_ACC64", "1")
    exact = cp.asnumpy(npc.nonpoly_block_gpu(cp, M, "pade", degs)[0]).astype(np.float64)
    monkeypatch.setenv("MLFRAME_NONPOLY_ACC64", "0")
    got = cp.asnumpy(npc.nonpoly_block_gpu(cp, M, "pade", degs)[0]).astype(np.float64)
    _double_acc(monkeypatch)
    ref = cp.asnumpy(npc.nonpoly_block_gpu(cp, M, "pade", degs)[0]).astype(np.float64)
    err_f, err_d = np.abs(got - exact), np.abs(ref - exact)
    assert np.quantile(err_f, 0.9999) <= 1.25 * np.quantile(err_d, 0.9999) + 1e-6
    ce = corr(exact)
    assert np.abs(corr(got) - ce).max() <= 1.25 * np.abs(corr(ref) - ce).max() + 1e-6
