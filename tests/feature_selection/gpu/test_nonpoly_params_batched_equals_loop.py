"""The vectorised parameter build of the non-polynomial cells gives the per-degree loop's cells bit for bit."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters.hermite_fe import _nonpoly_cells_gpu as np_gpu


def _matrix(n=4000, k=12, seed=0, dtype=np.float32):
    """A finite matrix with ordinary columns, a constant column and a near-constant one (the degenerate branches)."""
    r = np.random.default_rng(seed)
    m = r.standard_normal((n, k)).astype(dtype) * r.uniform(0.5, 5.0, k).astype(dtype)
    m[:, 0] = 3.0
    m[:, 1] = 1.0 + 1e-12 * r.standard_normal(n)
    return cp.asarray(m)


@pytest.mark.parametrize("basis", sorted(np_gpu.NONPOLY_BASES))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_params_equal_the_loop(basis, dtype, monkeypatch):
    """Same cells and labels for every basis, both dtypes, with degenerate columns."""
    m = _matrix(dtype=dtype)
    degrees = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    monkeypatch.setenv("MLFRAME_NONPOLY_PARAMS_FUSED", "0")  # both reference builds: the fused builder would bypass the loop switch
    monkeypatch.setenv("MLFRAME_NONPOLY_PARAMS_LOOP", "0")
    got = np_gpu.nonpoly_block_gpu(cp, m, basis, degrees)
    monkeypatch.setenv("MLFRAME_NONPOLY_PARAMS_LOOP", "1")
    want = np_gpu.nonpoly_block_gpu(cp, m, basis, degrees)
    assert (got is None) == (want is None)
    if got is None:
        return
    assert got[1] == want[1]
    np.testing.assert_array_equal(cp.asnumpy(got[0]), cp.asnumpy(want[0]))


@pytest.mark.parametrize("basis", sorted(np_gpu.NONPOLY_BASES))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("degrees", [[1, 2, 3, 4, 5, 6, 7, 8, 9], [2, 3], [5]])
def test_fused_cell_builder_equals_the_reference_build(basis, dtype, degrees, monkeypatch):
    """The one-launch cell-table builder gives the reference build's cells, labels and host params bit for bit, for every basis, both dtypes, degenerate columns included."""
    m = _matrix(dtype=dtype, seed=3)
    monkeypatch.setenv("MLFRAME_NONPOLY_PARAMS_FUSED", "1")
    got = np_gpu.nonpoly_block_gpu(cp, m, basis, degrees, with_params=True)
    monkeypatch.setenv("MLFRAME_NONPOLY_PARAMS_FUSED", "0")
    want = np_gpu.nonpoly_block_gpu(cp, m, basis, degrees, with_params=True)
    assert (got is None) == (want is None)
    if got is None:
        return
    assert got[1] == want[1]
    np.testing.assert_array_equal(cp.asnumpy(got[0]), cp.asnumpy(want[0]))
    assert repr(got[2]) == repr(want[2])


def test_fused_cell_builder_is_the_default_and_skips_the_reference_fill(monkeypatch):
    """By default the reference stack / scale fill is not reached: the builder alone writes the tables."""
    monkeypatch.delenv("MLFRAME_NONPOLY_PARAMS_FUSED", raising=False)
    calls = []
    monkeypatch.setattr(np_gpu, "_fill_cell_scale", lambda *a, **k: calls.append("fill"))
    monkeypatch.setattr(np_gpu, "_params_by_degree", lambda *a, **k: calls.append("by_degree"))
    built = []
    real_build = np_gpu._build_cells

    def _counting_build(*a, **k):
        """Record each use of the one-launch builder."""
        built.append(a[1])
        return real_build(*a, **k)

    monkeypatch.setattr(np_gpu, "_build_cells", _counting_build)
    out = np_gpu.nonpoly_block_gpu(cp, _matrix(), "rbf", [2, 3])
    assert out is not None and not calls and built == ["rbf"]
