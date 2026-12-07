"""``mi_from_joint_batch_dev`` (one launch, one block per table) equals the host plug-in MI of every table, and matches the single-table twin."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not cp.cuda.is_available(), reason="no usable CUDA device")

from mlframe.feature_selection.filters import _mah_twin_gpu as m


def _host_mi(j, n):
    """Host mi."""
    p = j / n
    px = p.sum(1, keepdims=True)
    py = p.sum(0, keepdims=True)
    mk = p > 0
    return float((p[mk] * np.log(p[mk] / (px @ py)[mk])).sum())


@pytest.mark.parametrize("T,Kx,Ky", [(3, 8, 4), (16, 64, 16)])
def test_batch_matches_host_and_single_table(T, Kx, Ky):
    """Check that batch matches host and single table."""
    rng = np.random.default_rng(1)
    n = 5000
    J = np.zeros((T, Kx, Ky), dtype=np.int64)
    for t in range(T):
        x = rng.integers(0, Kx, n)
        y = rng.integers(0, Ky, n)
        np.add.at(J[t], (x, y), 1)
    ns = np.full(T, n, dtype=np.int64)
    got = m.mi_from_joint_batch_dev(J, ns)
    assert got.shape == (T,)
    ref = np.array([_host_mi(J[t].astype(float), n) for t in range(T)])
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-12)
    single = np.array([m.mi_from_joint_dev(J[t], n) for t in range(T)])
    np.testing.assert_allclose(got, single, rtol=0.0, atol=1e-12)


def test_empty_batch_returns_empty():
    """Check that empty batch returns empty."""
    got = m.mi_from_joint_batch_dev(np.zeros((0, 4, 4), dtype=np.int64), np.zeros(0, dtype=np.int64))
    assert got.shape == (0,)
