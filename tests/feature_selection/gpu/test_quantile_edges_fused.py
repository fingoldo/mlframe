"""The fused edges kernel gives the reference chain's edges, keep flags, top codes and distinct counts, and the coders built on it give the same codes and level counts."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

pytestmark = pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")


def _rows(kind: str, n: int, rng) -> np.ndarray:
    """40 float32 rows of n values of the given shape of distribution."""
    if kind == "normal":
        return rng.standard_normal((40, n)).astype(np.float32)
    if kind == "few":
        return rng.integers(0, 5, (40, n)).astype(np.float32)
    if kind == "ties":
        return np.round(rng.standard_normal((40, n)), 1).astype(np.float32)
    if kind == "const":
        return np.full((40, n), 3.25, dtype=np.float32)
    v = rng.standard_normal((40, n)).astype(np.float32)  # mixed: a few constant and two-valued rows among continuous ones
    v[3] = 1.0
    v[7] = np.where(rng.random(n) < 0.5, -2.0, 5.0)
    return v


@pytest.mark.parametrize("real", [np.float32, np.float64])
@pytest.mark.parametrize("kind,n,n_bins", [("normal", 5000, 10), ("few", 3000, 32), ("ties", 2000, 64), ("const", 777, 3), ("mixed", 4000, 255)])
def test_fused_edges_equal_the_reference_chain(monkeypatch, real, kind, n, n_bins):
    """Edges, keep flags, top codes and distinct counts are bit-equal between the fused kernel and the reference chain."""
    import cupy as cp

    from mlframe.feature_selection.filters import _quantile_codes_gpu as qc

    rng = np.random.default_rng(5)
    vals = cp.asarray(np.sort(_rows(kind, n, rng), axis=1).astype(real))
    i0, i1, gamma = qc._edge_positions(n, n_bins)
    args = (cp, vals, cp.asarray(i0), cp.asarray(i1), cp.asarray(gamma), n_bins + 1, True)
    monkeypatch.setenv("MLFRAME_QUANTILE_EDGES_FUSED", "0")
    want = [cp.asnumpy(a) for a in qc._block_edges(*args)]
    monkeypatch.setenv("MLFRAME_QUANTILE_EDGES_FUSED", "1")
    got = [cp.asnumpy(a) for a in qc._block_edges(*args)]
    for name, g, w in zip(("edges", "keep", "counts"), got, want):
        assert g.dtype == w.dtype, name
        np.testing.assert_array_equal(g, w, err_msg=name)


@pytest.mark.parametrize("n_bins", [10, 255])
def test_resident_coder_codes_and_levels_do_not_depend_on_the_edges_path(monkeypatch, n_bins):
    """The resident coder gives the same codes and level counts on both edge paths, and the fused one really ran."""
    import cupy as cp

    from mlframe.feature_selection.filters import _quantile_codes_gpu as qc

    rng = np.random.default_rng(11)
    v_dev = cp.asarray(_rows("mixed", 20000, rng))
    launched = []
    real_get = qc._EDGES["float"].get

    def spy_get(*args, **kwargs):
        """Count the fused module fetches, then fetch."""
        launched.append(1)
        return real_get(*args, **kwargs)

    monkeypatch.setattr(qc._EDGES["float"], "get", spy_get)
    monkeypatch.setenv("MLFRAME_QUANTILE_EDGES_FUSED", "0")
    codes0, nx0 = qc.quantile_codes_resident_f32_device(cp, v_dev, n_bins)
    assert not launched
    monkeypatch.setenv("MLFRAME_QUANTILE_EDGES_FUSED", "1")
    codes1, nx1 = qc.quantile_codes_resident_f32_device(cp, v_dev, n_bins)
    assert launched, "the fused edges kernel did not run"
    np.testing.assert_array_equal(cp.asnumpy(codes1), cp.asnumpy(codes0))
    np.testing.assert_array_equal(nx1, nx0)
    # the level count is the top code + 1: the same as the maximum code of every row
    np.testing.assert_array_equal(nx1, cp.asnumpy(codes1.max(axis=1)).astype(np.int64) + 1)
