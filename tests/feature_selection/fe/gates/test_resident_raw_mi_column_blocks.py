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


def test_columns_scored_by_the_batch_mi_are_not_scored_again(monkeypatch):
    """The raw baseline takes the columns ``_mi_classif_batch`` already stored from the shared per-column table and scores only the new ones, with the same values."""
    import mlframe.feature_selection.filters._resident_raw_mi as R
    import mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_mi_backends as B
    from mlframe.feature_selection.filters._fe_resident_operands import clear_column_mi_memo, clear_fe_resident_operands

    monkeypatch.setattr("mlframe.feature_selection.filters._gpu_strict_fe.fe_gpu_resident_raw_baseline_enabled", lambda: True)
    monkeypatch.setattr(B, "_COLUMN_MEMO_MIN_CELLS", 1000)
    mat, y = _data(k=10)
    names = tuple(f"c{i}" for i in range(mat.shape[1]))
    clear_fe_resident_operands()
    clear_column_mi_memo()
    want = R.resident_raw_baseline_mi(mat, y, ("raw", names), nbins=10)
    clear_column_mi_memo()
    mat32 = np.ascontiguousarray(mat.astype(np.float32))
    B._mi_classif_batch(mat32[:, :6], y, nbins=10)  # stores six columns
    seen = []
    real = R._block_width
    monkeypatch.setattr(R, "_block_width", lambda n, k: (seen.append(k), real(n, k))[1])
    got = R.resident_raw_baseline_mi(mat32, y, ("raw", names), nbins=10)
    assert seen == [4]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
