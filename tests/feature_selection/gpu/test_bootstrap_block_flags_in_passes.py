"""The bootstrap walk's per-column non-finite flags and tie counts come out of the packing and unpacking passes: equal to ``isfinite().all()`` and ``tie.sum()`` of the block, and the walk
scores the same columns with the same MI as the route that computed them separately."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters import _bootstrap_rank_mi_gpu as B


def _block(n: int, width: int, seed: int) -> np.ndarray:
    """``(n, width)`` float32: distinct columns, a small grid (many ties), a column with a NaN, one with an inf, a constant one, a nearly distinct one (a single tie)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, width)).astype(np.float32)
    x[:, 1] = rng.integers(0, 40, n).astype(np.float32)
    x[5, 2] = np.nan
    x[7, 3] = np.inf
    x[:, 4] = 1.25
    x[10, 5] = x[20, 5]
    return x


@pytest.mark.parametrize("n, width, seed", [(3000, 12, 0), (257, 40, 1), (70000, 6, 2)])
def test_flags_equal_the_separate_reductions(n, width, seed):
    """Non-finite flags and tie counts of every column equal the block reductions; the rows and tie flags equal :func:`_sorted_block_packed`."""
    x = _block(n, width, seed)
    xd = cp.ascontiguousarray(cp.asarray(x).T)
    ord32, tie, flags = B._sorted_block_counted(cp, xd, width, n)
    ord_ref, tie_ref = B._sorted_block_packed(cp, xd, width, n)
    host = cp.asnumpy(flags)
    np.testing.assert_array_equal(host[:width] == 0, cp.asnumpy(cp.isfinite(xd).all(axis=1)))
    np.testing.assert_array_equal(host[width:], cp.asnumpy(tie_ref.sum(axis=1)))
    assert bool(cp.array_equal(tie, tie_ref)) and bool(cp.array_equal(ord32, ord_ref))


def test_the_walk_scores_the_same_columns_with_the_same_mi(monkeypatch):
    """``distinct_walk_gpu`` with the flags from the passes equals the route that reduces them separately (the argsort route)."""
    from mlframe.feature_selection.filters import _bootstrap_rank_mi_njit as H

    n = 4000
    rng = np.random.default_rng(4)
    x = _block(n, 10, 3)
    y = rng.integers(0, 3, n)
    reps = [np.sort(rng.integers(0, n, n)).astype(np.int64) for _ in range(6)]
    prep = H._resample_tables(reps, y, n, 8, True)
    got = B.distinct_walk_gpu(x, prep, 8)
    monkeypatch.setattr(B, "_sorted_block_counted", lambda *a: None)
    want = B.distinct_walk_gpu(x, prep, 8)
    assert got is not None and want is not None
    np.testing.assert_array_equal(got[1], want[1])
    np.testing.assert_allclose(got[0], want[0], rtol=0, atol=0)
