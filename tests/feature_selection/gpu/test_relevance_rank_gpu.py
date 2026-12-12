"""The device relevance ranking scores equal the host ``_relevance_score`` and the njit twin."""

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")


def test_device_scores_match_host_score_and_njit_twin():
    """Continuous, tied, constant and negative-zero columns score as on the host."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_extra_basis_fe_generate import _relevance_score
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._relevance_rank_gpu import relevance_score_njit, relevance_scores

    rng = np.random.default_rng(2)
    n = 30000
    u = rng.standard_normal(n).astype(np.float32)
    cols = {"a": u, "b": rng.standard_normal(n).astype(np.float32), "tied": np.round(u * 2).astype(np.float32), "const": np.full(n, 2.0, dtype=np.float32)}
    z = u.copy()
    z[::7] = 0.0
    z[3::7] = -0.0
    cols["zeros"] = z
    X = pd.DataFrame(cols)
    rows = np.arange(n)
    y = (np.sin(u) + 0.1 * rng.standard_normal(n)).astype(np.float32)
    yy = y.astype(np.float64) - float(y.mean())
    got = relevance_scores([X[c].to_numpy() for c in X.columns], yy)
    assert got is not None and len(got) == len(X.columns), "one device score per column"
    for c, g in zip(X.columns, got):
        host = _relevance_score(X, c, rows, yy)
        assert g == pytest.approx(host, rel=1e-9, abs=1e-12), c
        assert relevance_score_njit(X[c].to_numpy(), yy) == pytest.approx(host, rel=1e-9, abs=1e-12), c


def test_resident_scores_match_host_scores_and_skip_non_finite_columns():
    """Device-resident columns score as the host columns do, and a column with a non-finite value scores ``None``."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._relevance_rank_gpu import relevance_scores, relevance_scores_resident

    rng = np.random.default_rng(5)
    n = 20000
    cols = [rng.standard_normal(n).astype(np.float32) for _ in range(3)]
    bad = cols[1].copy()
    bad[17] = np.nan
    yy = rng.standard_normal(n)
    got = relevance_scores_resident([cp.asarray(cols[0]), cp.asarray(bad), cp.asarray(cols[2])], yy)
    want = relevance_scores([cols[0], cols[2]], yy)
    assert got[1] is None
    assert [got[0], got[2]] == pytest.approx(list(want), rel=1e-12)


def test_out_of_memory_block_is_halved_and_scores_are_unchanged(monkeypatch):
    """A device out-of-memory error on a wide block is retried in smaller blocks and gives the scores of the unsplit run."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _relevance_rank_gpu as mod

    rng = np.random.default_rng(7)
    n = 5000
    cols = [rng.standard_normal(n).astype(np.float32) for _ in range(6)]
    yy = rng.standard_normal(n)
    want = mod.relevance_scores(cols, yy)
    real = mod._sorted_keys
    sizes = []

    def flaky(cp_, block):
        """Run out of memory for a block of more than two columns."""
        sizes.append(int(block.shape[0]))
        if block.shape[0] > 2:
            raise cp.cuda.memory.OutOfMemoryError(1, 0)
        return real(cp_, block)

    monkeypatch.setattr(mod, "_sorted_keys", flaky)
    got = mod.relevance_scores(cols, yy)
    assert got == pytest.approx(list(want), rel=1e-12)
    assert sizes[0] == 6 and min(sizes) <= 2


def test_short_pool_does_not_abort_the_process_in_the_key_sort():
    """Under a pool limit that cannot hold the sort of the keys the scoring declines (``None``) instead of aborting inside thrust."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._relevance_rank_gpu import relevance_scores

    rng = np.random.default_rng(3)
    n = 200000
    cols = [rng.standard_normal(n).astype(np.float32) for _ in range(2)]
    yy = rng.standard_normal(n)
    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=12 << 20)
    with cp.cuda.using_allocator(pool.malloc):
        got = relevance_scores(cols, yy)
    assert got is None
