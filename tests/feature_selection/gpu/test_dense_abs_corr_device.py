"""The device twin of the dense |corr| matrix (``_dense_abs_corr_device``) gives the host build's names and every value a caller reads: the pairs at or above the threshold and
the block of the columns that have one. The cluster and diff-basis discoveries return the same answer with the device on and off."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests._cuda_require import require_cuda_device

cp = pytest.importorskip("cupy")
require_cuda_device()

from mlframe.feature_selection.filters import _dense_abs_corr_device as D
from mlframe.feature_selection.filters._orthogonal_cluster_basis_fe import detect_clusters_by_correlation
from mlframe.feature_selection.filters._orthogonal_diff_basis_fe import detect_correlated_pairs
from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_scoring_memo import orth_scoring_memo_scope


def _frame(n: int = 20000, k: int = 120, seed: int = 0) -> pd.DataFrame:
    """Clusters whose |corr| straddles 0.7, NaN holes, a duplicate, a linear copy, a constant and an all-NaN column among independent noise."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, k), dtype=np.float32)
    lat = rng.standard_normal((n, 8), dtype=np.float32)
    for j in range(40):
        A[:, j] = lat[:, j % 8] + (0.3 + 0.02 * (j // 8)) * rng.standard_normal(n, dtype=np.float32) * (1 + j % 3)
    A[rng.random(n) < 0.05, 7] = np.nan
    A[:, 60] = A[:, 61]
    A[:, 62] = 2 * A[:, 63] + 1
    A[:, 64] = 3.0
    A[:, 65] = np.nan
    return pd.DataFrame(A, columns=[f"c{i}" for i in range(A.shape[1])])


def _host(X: pd.DataFrame) -> tuple:
    """The host recipe over every column."""
    names, arrs = [], []
    for c in X.columns:
        a = D.host_filled(X, c, np.float32)
        if a is not None:
            names.append(c)
            arrs.append(a)
    return names, np.abs(np.corrcoef(np.vstack(arrs)))


@pytest.mark.parametrize("seed", [0, 1])
def test_device_matrix_equals_the_host_where_the_callers_read_it(monkeypatch, seed):
    """Same names; every pair at or above the threshold and the whole block of its columns bit-equal to the host; the rest within single-precision rounding."""
    monkeypatch.setenv("MLFRAME_GRAM_DEVICE", "1")
    X = _frame(seed=seed)
    calls: list = []
    real = D._device_unit_corr
    monkeypatch.setattr(D, "_device_unit_corr", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    got = D.dense_abs_corr_device(X, list(X.columns), np.float32, 0.7)
    assert calls and got is not None, "the device twin did not run"
    hn, hc = _host(X)
    dn, dc = got
    assert dn == hn and "c64" not in dn and "c65" not in dn
    near = np.flatnonzero((np.where(np.eye(len(hn), dtype=bool), 0.0, hc) >= 0.7 - D._MARGIN).any(axis=0))
    assert near.size > 0
    np.testing.assert_allclose(dc[np.ix_(near, near)], hc[np.ix_(near, near)], rtol=0, atol=1e-12)
    assert float(np.abs(dc - hc).max()) < 1e-4
    iu, ju = np.triu_indices(len(hn), 1)
    edges = lambda c: (c[iu, ju] >= 0.7) & (c[iu, ju] < 1.0 - 1e-12)
    assert np.array_equal(edges(dc), edges(hc)) and edges(hc).sum() > 0
    dup = (hn.index("c60"), hn.index("c61"))
    assert dc[dup] >= 1.0 - 1e-12, "the literal duplicate must stay at 1 (excluded by the callers' guard)"


def test_discoveries_are_the_same_with_the_device_on_and_off(monkeypatch):
    """Clusters and correlated pairs through the fit-scoped memo: the device build gives the host answer, and it is the device that built it."""
    X = _frame(seed=2)
    calls: list = []
    real = D._device_unit_corr
    monkeypatch.setattr(D, "_device_unit_corr", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    out = {}
    for side in ("0", "1"):
        monkeypatch.setenv("MLFRAME_GRAM_DEVICE", side)
        with orth_scoring_memo_scope():
            out[side] = (detect_clusters_by_correlation(X, corr_threshold=0.7), detect_correlated_pairs(X, corr_threshold=0.7))
    assert calls, "the device build did not run with the device forced"
    assert out["1"][0] == out["0"][0] and out["0"][0]
    assert [(a, b) for a, b, _c in out["1"][1]] == [(a, b) for a, b, _c in out["0"][1]] and out["0"][1]
    np.testing.assert_allclose([c for *_ab, c in out["1"][1]], [c for *_ab, c in out["0"][1]], rtol=0, atol=1e-12)


def test_a_mostly_correlated_frame_is_left_to_the_host(monkeypatch):
    """When most columns are near the threshold the exact block is most of the matrix, so the device declines and the host builds it."""
    monkeypatch.setenv("MLFRAME_GRAM_DEVICE", "1")
    rng = np.random.default_rng(3)
    base = rng.standard_normal(5000).astype(np.float32)
    X = pd.DataFrame({f"c{i}": base + 0.2 * rng.standard_normal(5000).astype(np.float32) for i in range(20)})
    assert D.dense_abs_corr_device(X, list(X.columns), np.float32, 0.7) is None


def test_double_precision_and_host_verdict_take_the_host(monkeypatch):
    """A double-precision request and a host verdict of the Gram entry both decline the device."""
    X = _frame(n=3000)
    monkeypatch.setenv("MLFRAME_GRAM_DEVICE", "1")
    assert D.dense_abs_corr_device(X, list(X.columns), np.float64, 0.7) is None
    monkeypatch.setenv("MLFRAME_GRAM_DEVICE", "0")
    assert D.dense_abs_corr_device(X, list(X.columns), np.float32, 0.7) is None
