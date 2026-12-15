"""Version 3 of the float32 non-polynomial cells (the default: the per-cell scale precomputed, no shared staging) gives the values of version 2 bit for bit."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters.hermite_fe import _nonpoly_cells_gpu as npc


def _cells(monkeypatch, M, basis, degrees, v2):
    """The cell block of ``M`` under version 2 (``v2``) or the default."""
    monkeypatch.setenv("MLFRAME_NONPOLY_V2", "1" if v2 else "0")
    monkeypatch.delenv("MLFRAME_NONPOLY_ACC64", raising=False)
    return npc.nonpoly_block_gpu(cp, M, basis, degrees)


@pytest.mark.parametrize("basis", ["fourier", "rbf", "sigmoid", "pade"])
@pytest.mark.parametrize("n_cols", [7, 200])  # 14 cells (version 2 staged them) and 400 cells (version 2 computed the scale per element)
def test_version_3_equals_version_2(monkeypatch, basis, n_cols):
    """Each basis, below and above the 256 cells version 2 staged: the same cells, bit for bit."""
    rng = np.random.default_rng(11)
    Mh = rng.standard_normal((4000, n_cols)).astype(np.float32) * rng.uniform(0.1, 50.0, n_cols).astype(np.float32) + rng.uniform(-5, 5, n_cols).astype(np.float32)
    Mh[:, 0] = 3.0  # a constant column: the degenerate rule (scale 0) of fourier and pade
    M = cp.asarray(Mh)
    ref, ref_cells = _cells(monkeypatch, M, basis, [1, 2, 3], v2=True)
    new, new_cells = _cells(monkeypatch, M, basis, [1, 2, 3], v2=False)
    assert new_cells == ref_cells
    assert bool(cp.all((new == ref) | (cp.isnan(new) & cp.isnan(ref))))


def test_the_default_float_module_is_version_3(monkeypatch):
    """With no switch set float32 values run version 3, version 2 under ``MLFRAME_NONPOLY_V2=1``, version 1 under ``MLFRAME_NONPOLY_ACC64=1``; double values keep the double module."""
    monkeypatch.delenv("MLFRAME_NONPOLY_V2", raising=False)
    monkeypatch.delenv("MLFRAME_NONPOLY_ACC64", raising=False)
    assert npc._module_key(4) == "float_v3" and npc._module_key(8) == "double"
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
