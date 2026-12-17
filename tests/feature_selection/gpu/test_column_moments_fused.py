"""The fused column moments (``_column_moments_fused_gpu``) equal the host twin, and the basis statistics and the float32 non-polynomial cells run their fast paths."""

import math

import numpy as np
import pytest

from tests._cuda_require import require_cuda_device


def _block(n: int, m: int, dtype) -> np.ndarray:
    """Columns that stress the one-pass moments: a 1e6 offset, a sorted column, a lognormal and a Pareto tail, then plain normals."""
    rng = np.random.default_rng(0)
    h = rng.standard_normal((n, m)) * 3
    h[:, 0] += 1e6
    if m > 1:
        h[:, 1] = np.sort(h[:, 1]) * 100
    if m > 2:
        h[:, 2] = np.exp(rng.standard_normal(n) * 2)
    if m > 3:
        h[:, 3] = rng.pareto(1.2, n) * 1e3
    return h.astype(dtype)


@pytest.mark.parametrize("geometry", [(2048, 8), (8192, 16), (16384, 32), (64, 16)])
@pytest.mark.parametrize("shape", [(100000, 40), (7, 33), (1, 5), (8193, 3), (20000, 300)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_moments_equal_the_host_twin(dtype, shape, geometry):
    """Mean within a few ulps of the column magnitude of the exact (``math.fsum``) mean, plus float rounding for float32 blocks whose group sums run in float; std within
    float rounding of the double host value; min and max exactly. (numpy's own pairwise mean is up to about a hundred ulps from the exact one on these columns.)
    """
    cp = pytest.importorskip("cupy")
    require_cuda_device()
    from mlframe.feature_selection.filters._column_moments_fused_gpu import column_moments, column_moments_host

    h = _block(*shape, dtype)
    mean, std, mn, mx = (cp.asnumpy(v) for v in column_moments(cp, cp.asarray(h), rows_per_chunk=geometry[0], group=geometry[1]))
    _hm, hs, hmn, hmx = column_moments_host(h)
    assert mean.dtype == np.float64 and std.dtype == np.float64 and mn.dtype == h.dtype
    assert (mn == hmn).all() and (mx == hmx).all()
    rtol = 2e-6 if dtype == np.float32 else 1e-11
    scale = np.maximum(hs, 1e-30)
    exact = np.array([math.fsum(h[:, j].astype(np.float64)) / h.shape[0] for j in range(h.shape[1])])
    ulps = np.spacing(np.abs(h).max(axis=0).astype(np.float64))
    assert (np.abs(mean - exact) <= rtol * scale + 16 * ulps).all()
    assert np.max(np.abs(std - hs) / scale) < rtol


def test_geometry_env_override_is_used(monkeypatch):
    """``MLFRAME_COL_MOMENTS_GEOMETRY=rows,group`` overrides the tuned geometry."""
    from mlframe.feature_selection.filters import _column_moments_fused_gpu as cm

    monkeypatch.setenv("MLFRAME_COL_MOMENTS_GEOMETRY", "4096,32")
    assert cm._geometry(100000, 64) == (4096, 32)


def test_basis_statistics_run_the_fused_pass(monkeypatch):
    """The column min / max, mean / std and the centring mean of the basis preprocess come from the fused pass by default, and from the tiled kernels under the rollback switch."""
    cp = pytest.importorskip("cupy")
    require_cuda_device()
    from mlframe.feature_selection.filters import _column_moments_fused_gpu as cm
    from mlframe.feature_selection.filters import _gpu_resident_basis as B

    calls = []
    real = cm.column_moments

    def counting(cp_, M, **kw):
        """The fused pass, counted."""
        calls.append(M.shape)
        return real(cp_, M, **kw)

    monkeypatch.setattr(cm, "column_moments", counting)
    M = cp.asarray(_block(5000, 6, np.float32))
    mn, mx = B._col_minmax(cp, M)
    _mean, std = B._col_meanstd(cp, M)
    B._centred_block(cp, M, np.float32)
    assert len(calls) == 3
    h = cp.asnumpy(M)
    assert (cp.asnumpy(mn) == h.min(axis=0)).all() and (cp.asnumpy(mx) == h.max(axis=0)).all()
    np.testing.assert_allclose(cp.asnumpy(std), h.astype(np.float64).std(axis=0), rtol=2e-6)
    calls.clear()
    monkeypatch.setenv("MLFRAME_COL_MOMENTS_FUSED", "0")
    B._col_minmax(cp, M)
    B._col_meanstd(cp, M)
    assert calls == []


def test_float32_nonpoly_cells_run_the_float_kernel(monkeypatch):
    """float32 blocks use the float-transcendental cells (``sinpif``, ``expf``: version 3 by default); ``MLFRAME_NONPOLY_ACC64=1`` restores the double version."""
    from mlframe.feature_selection.filters.hermite_fe import _nonpoly_cells_gpu as nc

    monkeypatch.delenv("MLFRAME_NONPOLY_V2", raising=False)
    assert nc._module_key(4) in ("float_v3_accf", "float_v3") and nc._module_key(8) == "double"  # version 3, in float or (strict criterion dtype) double arithmetic
    assert "sinpif" in nc._SRC_F32_V3 and "expf" in nc._SRC_F32_V3
    monkeypatch.setenv("MLFRAME_NONPOLY_ACC64", "1")
    assert nc._module_key(4) == "float_acc64"


@pytest.mark.parametrize("basis", ["fourier", "rbf", "sigmoid", "pade"])
def test_float_cells_track_the_double_cells(basis, monkeypatch):
    """The float cells of a large-offset and a wide column stay within float rounding of the double version (the centring and the fourier phase are double)."""
    cp = pytest.importorskip("cupy")
    require_cuda_device()
    from mlframe.feature_selection.filters.hermite_fe._nonpoly_cells_gpu import nonpoly_block_gpu

    rng = np.random.default_rng(3)
    M = cp.asarray(np.column_stack([rng.normal(size=20000) * 0.5 + 1e6, rng.uniform(-50, 50, 20000), rng.exponential(size=20000)]).astype(np.float32))
    new, cells = nonpoly_block_gpu(cp, M, basis, [1, 2, 3, 5, 9])
    monkeypatch.setenv("MLFRAME_NONPOLY_ACC64", "1")
    old, cells_old = nonpoly_block_gpu(cp, M, basis, [1, 2, 3, 5, 9])
    assert cells == cells_old
    a, b = cp.asnumpy(new).astype(np.float64), cp.asnumpy(old).astype(np.float64)
    if basis == "pade":
        mask = np.abs(b) < 100  # near a pole of 1 / (1 + z^d) the float rounding of z is amplified
        np.testing.assert_allclose(a[mask], b[mask], atol=2e-5, rtol=1e-4)
    else:
        np.testing.assert_allclose(a, b, atol=5e-6, rtol=1e-5)


def test_geometry_sweep_runs_and_picks_a_device_geometry(monkeypatch):
    """The tuning entry's sweep runs end to end on a reduced grid; every geometry agrees with the host twin within the entry's tolerance, and a device geometry wins."""
    pytest.importorskip("cupy")
    require_cuda_device()
    from mlframe.feature_selection.filters import _column_moments_fused_ktc as ktc

    monkeypatch.setattr(ktc, "_SWEEP_ROWS", [20000])
    monkeypatch.setattr(ktc, "_SWEEP_COLS", [64])
    regions = ktc._run_sweep()
    assert regions
    choices = {str(r.get("backend_choice", "")) for r in regions}
    assert choices and all(ktc._parse(c) is not None for c in choices), choices
