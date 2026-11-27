"""The device occupied-joint-cell count equals the host kernel's integers (dense, sparse, mixed bin counts, a pair too wide for shared memory)."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _occupied_joint_k_gpu as G
from mlframe.feature_selection.filters import _permutation_null as P

pytestmark = pytest.mark.skipif(not cp.cuda.is_available(), reason="no usable CUDA device")


def _case(n, nbins, seed):
    """Codes of the given bin counts, every third column a noisy copy of the one before (sparse joint tables)."""
    rng = np.random.default_rng(seed)
    data = np.stack([rng.integers(0, nb, n) for nb in nbins], axis=1).astype(np.int16)
    for j in range(1, len(nbins), 3):
        data[:, j] = np.clip(data[:, j - 1] + rng.integers(-1, 2, n), 0, nbins[j] - 1)
    return data


@pytest.mark.parametrize("nbins", [[48] * 14, [3, 10, 7, 32, 2, 48, 16, 5, 20, 48], [200, 100, 12, 48, 90, 8]])
def test_device_equals_host(nbins):
    """Every pair's count equals the host kernel's (the third case has 200 x 100 tables: those pairs go to the host kernel)."""
    data = _case(12000, nbins, 0)
    k = len(nbins)
    ii, jj = np.triu_indices(k, 1)
    pa, pb, nb = ii.astype(np.int64), jj.astype(np.int64), np.asarray(nbins, dtype=np.int64)
    ref = P._pairwise_occupied_joint_k_host(data, pa, pb, nb)
    got = G.occupied_joint_k_device(data, pa, pb, nb)
    assert got is not None and np.array_equal(got, ref)
