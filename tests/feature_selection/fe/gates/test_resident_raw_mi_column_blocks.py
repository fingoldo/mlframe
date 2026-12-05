"""The resident raw-baseline MI scores the columns in blocks that fit the pool and returns the values of one whole-matrix pass."""

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]


def _data(n=6000, k=10, seed=0):
    """Columns of mixed strength against a binary target."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    mat = rng.standard_normal((n, k))
    mat[:, 0] += 1.5 * y
    mat[:, 3] -= 0.8 * y
    return mat, y


@pytest.mark.parametrize("rank_binning", [False, True])
def test_blocks_give_the_whole_matrix_values(monkeypatch, rank_binning):
    """Width 3 over ten columns equals one pass over all of them, for the edge and the rank binner."""
    import mlframe.feature_selection.filters._resident_raw_mi as R
    from mlframe.feature_selection.filters._fe_resident_operands import clear_fe_resident_operands

    monkeypatch.setattr("mlframe.feature_selection.filters._gpu_strict_fe.fe_gpu_resident_raw_baseline_enabled", lambda: True)
    mat, y = _data()
    names = tuple(f"c{i}" for i in range(mat.shape[1]))
    clear_fe_resident_operands()
    monkeypatch.setattr(R, "_block_width", lambda n, k: k)
    whole = R.resident_raw_baseline_mi(mat, y, ("raw", names), nbins=10, rank_binning=rank_binning)
    clear_fe_resident_operands()
    monkeypatch.setattr(R, "_block_width", lambda n, k: 3)
    blocked = R.resident_raw_baseline_mi(mat, y, ("raw", names), nbins=10, rank_binning=rank_binning)
    assert whole is not None and blocked is not None
    assert whole.shape == (mat.shape[1],) and whole[0] > whole[1]
    np.testing.assert_allclose(blocked, whole, rtol=0, atol=1e-12)
