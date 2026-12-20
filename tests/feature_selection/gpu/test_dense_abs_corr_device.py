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


def test_near_threshold_block_takes_the_blocked_build_past_the_memory_bound(monkeypatch):
    """Past the memory bound the exact values of the columns near the threshold come from the blocked |corr| build: the same matrix as the stacked one to rounding."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_scoring_memo as M

    monkeypatch.setenv("MLFRAME_GRAM_DEVICE", "1")
    X = _frame(n=8000, seed=2)
    monkeypatch.setattr(M, "_corr_needs_blocks", lambda k, n: False)
    ref = D.dense_abs_corr_device(X, list(X.columns), np.float32, 0.7)
    calls: list = []
    real = M._blocked_abs_corrcoef
    monkeypatch.setattr(M, "_corr_needs_blocks", lambda k, n: True)
    monkeypatch.setattr(M, "_blocked_abs_corrcoef", lambda rows: (calls.append(len(rows)), real(rows))[1])
    got = D.dense_abs_corr_device(X, list(X.columns), np.float32, 0.7)
    assert ref is not None and got is not None and calls
    assert got[0] == ref[0]
    np.testing.assert_allclose(got[1], ref[1], rtol=0, atol=1e-15)


def test_a_frame_the_store_does_not_hold_streams_its_rows_with_the_host_values(monkeypatch):
    """Without the frame on the card the host-filled columns go up in row chunks (several here) and the matrix still equals the host build where the callers read it."""
    from mlframe.feature_selection.filters import _fe_frame_device_store as store

    monkeypatch.setenv("MLFRAME_GRAM_DEVICE", "1")
    monkeypatch.setattr(store, "frame_matrix", lambda *a, **k: None)
    monkeypatch.setattr(D, "_STREAM_CHUNK_BYTES", 4 * 120 * 3000)  # 3000-row chunks of 20000 rows: six full ones and a short tail
    X = _frame(seed=2)
    calls: list = []
    real = D._streamed_unit_corr
    monkeypatch.setattr(D, "_streamed_unit_corr", lambda *a, **k: (calls.append(real(*a, **k)), calls[-1])[1])
    got = D.dense_abs_corr_device(X, list(X.columns), np.float32, 0.7)
    assert calls and got is not None, "the streamed route did not run"
    gram = calls[0][0]
    assert np.array_equal(gram, gram.T), "the streamed matrix is mirrored from one triangle"
    hn, hc = _host(X)
    dn, dc = got
    assert dn == hn
    near = np.flatnonzero((np.where(np.eye(len(hn), dtype=bool), 0.0, hc) >= 0.7 - D._MARGIN).any(axis=0))
    assert near.size > 0
    np.testing.assert_allclose(dc[np.ix_(near, near)], hc[np.ix_(near, near)], rtol=0, atol=1e-12)
    assert float(np.abs(dc - hc).max()) < 1e-4


def test_the_streamed_plan_shrinks_the_chunk_then_cuts_the_gram_into_bands(monkeypatch):
    """At 30000 x 10000 the plan fits the room: full chunks with the whole Gram, smaller chunks, then column bands; nothing below the smallest band."""
    for limit, want in ((900 << 20, (1, 3355)), (600 << 20, (1, 838))):
        monkeypatch.setattr(D, "_pool_has_room", lambda cp_, nbytes, sizing, _l=limit: nbytes <= _l)
        assert D._stream_plan(cp, 10000, 30000) == want
    monkeypatch.setattr(D, "_pool_has_room", lambda cp_, nbytes, sizing: nbytes <= (300 << 20))
    bands, chunk = D._stream_plan(cp, 10000, 30000)
    assert bands == 2 and 4 * 10000 * 5000 + 12 * 10000 * chunk + 8 * 10000 <= 300 << 20
    monkeypatch.setattr(D, "_pool_has_room", lambda cp_, nbytes, sizing: nbytes <= (10 << 20))
    assert D._stream_plan(cp, 10000, 30000) is None


@pytest.mark.parametrize("bands", [2, 3])
def test_a_banded_gram_gives_the_host_values(monkeypatch, bands):
    """The Gram in column bands (a card without room for the whole one) is symmetric and equals the host build where the callers read it, like the whole route."""
    from mlframe.feature_selection.filters import _fe_frame_device_store as store

    monkeypatch.setenv("MLFRAME_GRAM_DEVICE", "1")
    monkeypatch.setattr(store, "frame_matrix", lambda *a, **k: None)
    monkeypatch.setattr(D, "_stream_plan", lambda cp_, p, n: (bands, 3000))
    X = _frame(seed=4)
    calls: list = []
    real = D._banded_abs_corr
    monkeypatch.setattr(D, "_banded_abs_corr", lambda *a, **k: (calls.append(real(*a, **k)), calls[-1])[1])
    got = D.dense_abs_corr_device(X, list(X.columns), np.float32, 0.7)
    assert calls and got is not None, "the banded route did not run"
    assert np.array_equal(calls[0], calls[0].T), "the banded matrix is mirrored from its lower triangle"
    hn, hc = _host(X)
    dn, dc = got
    assert dn == hn
    near = np.flatnonzero((np.where(np.eye(len(hn), dtype=bool), 0.0, hc) >= 0.7 - D._MARGIN).any(axis=0))
    assert near.size > 0
    np.testing.assert_allclose(dc[np.ix_(near, near)], hc[np.ix_(near, near)], rtol=0, atol=1e-12)
    assert float(np.abs(dc - hc).max()) < 1e-4


def test_the_streamed_route_declines_without_room(monkeypatch):
    """No room on the card for the Gram and a chunk: None, and the host build decides."""
    from mlframe.feature_selection.filters import _fe_frame_device_store as store
    from mlframe.feature_selection.filters import _fe_gpu_vram as vram

    monkeypatch.setenv("MLFRAME_GRAM_DEVICE", "1")
    monkeypatch.setattr(store, "frame_matrix", lambda *a, **k: None)
    monkeypatch.setattr(vram, "fe_gpu_has_vram_cushion", lambda *a, **k: False)
    assert D.dense_abs_corr_device(_frame(n=2000, seed=3), [f"c{i}" for i in range(120)], np.float32, 0.7) is None


def test_no_room_for_the_whole_matrix_or_a_failed_store_pass_streams_the_rows(monkeypatch):
    """A card without room for the store route's whole-matrix pass, or a store pass that fails (an out-of-memory on the Gram), streams the row chunks instead of
    handing the matrix to the host; the names and the values the callers read are the host's."""
    from mlframe.feature_selection.filters import _fe_gpu_vram as vram
    from mlframe.feature_selection.filters import _mrmr_degenerate as deg

    monkeypatch.setenv("MLFRAME_GRAM_DEVICE", "1")
    X = _frame(seed=4)
    hn, hc = _host(X)
    near = np.flatnonzero((np.where(np.eye(len(hn), dtype=bool), 0.0, hc) >= 0.7 - D._MARGIN).any(axis=0))
    real_streamed, real_cushion = D._streamed_unit_corr, vram.fe_gpu_has_vram_cushion
    calls: list = []
    monkeypatch.setattr(D, "_streamed_unit_corr", lambda *a, **k: (calls.append(1), real_streamed(*a, **k))[1])
    monkeypatch.setattr(vram, "fe_gpu_has_vram_cushion", lambda b=0, **k: False if k.get("sizing") else real_cushion(b, **k))
    got = D.dense_abs_corr_device(X, list(X.columns), np.float32, 0.7)
    assert calls == [1] and got is not None and got[0] == hn
    np.testing.assert_allclose(got[1][np.ix_(near, near)], hc[np.ix_(near, near)], rtol=0, atol=1e-12)
    monkeypatch.setattr(vram, "fe_gpu_has_vram_cushion", real_cushion)

    booms: list = []

    def boom(*a, **k):
        """The Gram allocation of the store pass runs out of memory."""
        booms.append(1)
        raise cp.cuda.memory.OutOfMemoryError(400_000_000, 0, 0)

    monkeypatch.setattr(deg, "_gram_of_finite_device_matrix", boom)
    got = D.dense_abs_corr_device(X, list(X.columns), np.float32, 0.7)
    assert booms == [1] and calls == [1, 1] and got is not None and got[0] == hn
    np.testing.assert_allclose(got[1][np.ix_(near, near)], hc[np.ix_(near, near)], rtol=0, atol=1e-12)
