"""The OOF-warp pointwise MI in two launches (counts, then the per-column table gathered) equals the cupy chain it replaces bit for bit, with and without the row mask, its counts on the
stream's self-clearing workspace (default) or in a fresh zeroed buffer (``MLFRAME_POINTWISE_WORKSPACE=0``)."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters import _oof_warp_gpu as W
from mlframe.feature_selection.filters import _pointwise_mi_gpu as P


@pytest.mark.parametrize("n_cols, rows, n_codes, ky, seed", [(7, 5001, 8, 2, 0), (1, 300, 16, 3, 1), (40, 1000, 5, 4, 2), (3, 70000, 32, 2, 3)])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("workspace", ["1", "0"])
def test_the_two_launch_form_equals_the_cupy_chain(n_cols, rows, n_codes, ky, seed, masked, workspace, monkeypatch):
    """Same counts, the same double table operations: equal arrays, an empty code (never occupied) and rows off the mask included."""
    monkeypatch.setenv("MLFRAME_POINTWISE_WORKSPACE", workspace)
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, n_codes - 1, size=(n_cols, rows)).astype(np.int32)  # the top code stays empty
    y = rng.integers(0, ky, rows).astype(np.int32)
    mask = cp.asarray(rng.random((n_cols, rows)) < 0.7) if masked else None
    want = W._pointwise(cp, cp.asarray(codes), cp.asarray(y), n_codes, ky, mask)
    got = P.pointwise_mi(cp, cp.asarray(codes), cp.asarray(y), n_codes, ky, mask)
    assert got is not None and got.dtype == want.dtype
    assert bool(cp.array_equal(got, want))


def test_the_block_stats_route_takes_the_two_launch_form(monkeypatch):
    """``_pointwise_fused`` answers from the two kernels (the cupy chain is not run) and declines to the chain for another code type."""
    chain = []
    real = W._pointwise
    monkeypatch.setattr(W, "_pointwise", lambda *a, **k: (chain.append(1), real(*a, **k))[1])
    rng = np.random.default_rng(9)
    codes = cp.asarray(rng.integers(0, 6, size=(4, 900)).astype(np.int32))
    y = cp.asarray(rng.integers(0, 2, 900).astype(np.int32))
    W._pointwise_fused(cp, codes, y, 6, 2)
    assert chain == []
    W._pointwise_fused(cp, codes.astype(cp.int64), y, 6, 2)
    assert chain == [1]


def test_the_counts_need_no_memset_and_stay_zero(monkeypatch):
    """Repeated calls of changing shapes on the default workspace: no ``cupy.zeros``, each equal to the cupy chain, and the counts and arrival counters zero after each call."""
    from mlframe.feature_selection.filters._zeroed_workspace import zeroed_workspace

    monkeypatch.setenv("MLFRAME_POINTWISE_WORKSPACE", "1")
    rng = np.random.default_rng(11)
    cases = []
    for n_cols, rows, n_codes, ky in ((7, 5001, 8, 2), (40, 70000, 5, 4), (1, 300, 16, 3), (7, 5001, 8, 2)):
        codes = cp.asarray(rng.integers(0, n_codes, size=(n_cols, rows)).astype(np.int32))
        y = cp.asarray(rng.integers(0, ky, rows).astype(np.int32))
        cases.append((codes, y, n_codes, ky, W._pointwise(cp, codes, y, n_codes, ky, None)))
    calls = []
    real = cp.zeros
    monkeypatch.setattr(cp, "zeros", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    assert len(cases) == 4
    for codes, y, n_codes, ky, want in cases:
        assert bool(cp.array_equal(P.pointwise_mi(cp, codes, y, n_codes, ky), want))
        assert int(zeroed_workspace(cp, "pointwise_counts", 1, np.int32).sum()) == 0
        assert int(zeroed_workspace(cp, "pointwise_arrivals", 1, np.uint32).sum()) == 0
    assert not calls
