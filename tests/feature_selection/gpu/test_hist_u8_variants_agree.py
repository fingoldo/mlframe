"""The byte-code shared-memory joint histogram kernels (v2, v3 bank-padded, v4 rows in flight) return the same counts as a host bincount, for even and odd cell counts and for row counts that are not a multiple of the unroll."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_batched_mi_cmi_hist as hist_kernels


def _host_counts(x: np.ndarray, b: np.ndarray, kx: int, kb: int) -> np.ndarray:
    """Per-column joint counts of the codes ``x`` (n, K) with ``b`` (n,), shape (K, kx*kb)."""
    k = x.shape[1]
    out = np.zeros((k, kx * kb), dtype=np.int64)
    for j in range(k):
        out[j] = np.bincount(x[:, j].astype(np.int64) * kb + b, minlength=kx * kb)
    return out


@pytest.mark.parametrize("variant", ["v3", "v4"])
@pytest.mark.parametrize("n,k,kx,kb", [(1, 3, 4, 2), (7, 5, 10, 3), (1001, 37, 10, 10), (5003, 33, 7, 5), (20000, 150, 16, 4)])
def test_variants_equal_the_host_counts(monkeypatch, variant, n, k, kx, kb):
    """Every shape (single row, tails, odd and even cell counts, a column tile that is partly filled) gives the host's counts."""
    monkeypatch.setenv("MLFRAME_HIST_SMEM_VARIANT", variant)
    rng = np.random.default_rng(n + k)
    x = rng.integers(0, kx, (n, k)).astype(np.uint8)
    b = rng.integers(0, kb, n).astype(np.int64)
    got = cp.asnumpy(hist_kernels._batched_joint_counts2(cp.asarray(x), cp.asarray(b), kx, kb))
    assert np.array_equal(got, _host_counts(x, b, kx, kb))


def test_v2_stays_selectable(monkeypatch):
    """``MLFRAME_HIST_SMEM_V3=0`` keeps the v2 kernel and its counts."""
    monkeypatch.setenv("MLFRAME_HIST_SMEM_V3", "0")
    rng = np.random.default_rng(3)
    x = rng.integers(0, 10, (3000, 40)).astype(np.uint8)
    b = rng.integers(0, 10, 3000).astype(np.int64)
    assert np.array_equal(cp.asnumpy(hist_kernels._batched_joint_counts2(cp.asarray(x), cp.asarray(b), 10, 10)), _host_counts(x, b, 10, 10))
