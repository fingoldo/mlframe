"""The row-split mode of the fused observed-MI kernel (narrow matrices) returns the unsplit kernel's MI and occupied bins bit for bit, in its one self-zeroing launch (default) and as the memset, split and statistic launches."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cupy")

from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_analytic_gpu as g


@pytest.mark.parametrize("once", ["1", "0"])
@pytest.mark.parametrize("n_cols", [3, 40, 300, 700])
def test_split_equals_unsplit(monkeypatch, n_cols, once):
    """Forcing 1 split and forcing 6 splits give identical outputs, including a row count that does not divide evenly."""
    import cupy as cp

    monkeypatch.setenv("MLFRAME_ANALYTIC_SPLIT_ONCE", once)
    rng = np.random.default_rng(n_cols)
    n = 50_003
    codes = cp.asarray(rng.integers(0, 12, (n, n_cols)).astype(np.int8))
    yc = rng.integers(0, 3, n).astype(np.int64)
    monkeypatch.setattr(g, "_row_splits", lambda cp_, blocks, n_: 1)
    mi1, b1 = g._fused_observed_mi_and_bins(codes, yc, 3)
    monkeypatch.setattr(g, "_row_splits", lambda cp_, blocks, n_: 6)
    mi6, b6 = g._fused_observed_mi_and_bins(codes, yc, 3)
    assert np.array_equal(mi1, mi6) and np.array_equal(b1, b6)
    assert (b1 > 1).all()


def test_split_chosen_for_a_narrow_matrix_only():
    """A 40-column matrix is cut into row splits; a wide one keeps the unsplit kernel."""
    import cupy as cp

    assert g._row_splits(cp, 2, 100_000) > 1
    assert g._row_splits(cp, 100000, 100_000) == 1
    assert g._row_splits(cp, 2, 4_000) == 1


def test_the_split_launch_leaves_its_workspace_zeroed(monkeypatch):
    """The self-zeroing split launch puts its count table and arrival counters back to zero: repeated calls of other shapes on the same workspace keep the unsplit results, with no memset."""
    import cupy as cp

    from mlframe.feature_selection.filters._zeroed_workspace import zeroed_workspace

    monkeypatch.setenv("MLFRAME_ANALYTIC_SPLIT_ONCE", "1")
    zeros = []
    real_zeros = cp.zeros
    monkeypatch.setattr(cp, "zeros", lambda *a, **k: (zeros.append(a), real_zeros(*a, **k))[1])
    rng = np.random.default_rng(1)
    for n_cols, kx, ky in ((40, 12, 3), (7, 30, 5), (130, 4, 2)):
        n = 40_001
        codes = cp.asarray(rng.integers(0, kx, (n, n_cols)).astype(np.int8))
        yc = rng.integers(0, ky, n).astype(np.int64)
        monkeypatch.setattr(g, "_row_splits", lambda cp_, blocks, n_: 1)
        want = g._fused_observed_mi_and_bins(codes, yc, ky)
        monkeypatch.setattr(g, "_row_splits", lambda cp_, blocks, n_: 5)
        for _ in range(2):
            got = g._fused_observed_mi_and_bins(codes, yc, ky)
            assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
        assert int(zeroed_workspace(cp, "analytic_split_hist", 1, np.int32).sum()) == 0
        assert int(zeroed_workspace(cp, "analytic_split_arrivals", 1, np.uint32).sum()) == 0
    assert not zeros
