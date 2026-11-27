"""The two-phase occupied-joint-cell kernel counts the same cells as the first-version kernel on dense, sparse, tiny and short tables."""

import numpy as np

from mlframe.feature_selection.filters import _permutation_null as P


def _case(n, k, nbins, seed):
    """Random columns of the given bin counts, some correlated so their joint tables stay sparse, as the column-major matrix the kernels read."""
    rng = np.random.default_rng(seed)
    cm = np.stack([rng.integers(0, nb, n) for nb in nbins]).astype(np.int8)
    for j in range(1, k, 3):
        cm[j] = np.clip(cm[j - 1] + rng.integers(-1, 2, n), 0, nbins[j] - 1)
    return cm


def _compare(cm, nbins):
    """Both kernels over every pair of the columns."""
    k = cm.shape[0]
    ii, jj = np.triu_indices(k, 1)
    nb = np.asarray(nbins, dtype=np.int64)
    args = (cm, ii.astype(np.int64), jj.astype(np.int64), nb[ii], nb[jj])
    return P._occupied_joint_k_cm_njit(*args), P._occupied_joint_k_cm_twophase_njit(*args)


def test_dense_tables_equal_first_version():
    """48-bin columns over 30000 rows: tables fill early."""
    nbins = [48] * 24
    ref, got = _compare(_case(30000, 24, nbins, 0), nbins)
    assert np.array_equal(ref, got)


def test_sparse_and_mixed_tables_equal_first_version():
    """Mixed bin counts and correlated columns leave cells empty for the whole scan."""
    nbins = [48, 10, 3, 32, 48, 7, 2, 16, 48, 48, 5, 20] * 2
    ref, got = _compare(_case(9000, len(nbins), nbins, 1), nbins)
    assert np.array_equal(ref, got)


def test_few_rows_and_constant_columns():
    """Fewer rows than the first chunk, and a constant column (one occupied bin)."""
    nbins = [4, 6, 8, 3, 5]
    cm = _case(300, 5, nbins, 2)
    cm[2] = 0
    ref, got = _compare(cm, nbins)
    assert np.array_equal(ref, got)
