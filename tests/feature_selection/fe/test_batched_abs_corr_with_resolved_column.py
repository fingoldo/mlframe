"""The batched |corr| of a pair's configs runs on the device even when one of the columns was already resolved to the host (it used to decline the whole batch)."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def test_batch_covers_a_host_resolved_column(monkeypatch):
    """One resolved column no longer sends every config of the pair to the per-config loop; the values match the host Pearson |corr|."""
    import mlframe.feature_selection.filters._gpu_resident_fe as resident
    from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_score_steps as steps

    rng = np.random.default_rng(0)
    n = 2000
    cols = rng.standard_normal((n, 3)).astype(np.float32)
    y = (cols[:, 0] + 0.5 * rng.standard_normal(n)).astype(np.float32)

    def fake_materialise(tv, a, b, ops, return_cm=False):
        """Column ``a[i]`` of the operand table for every requested config."""
        block = tv[:, cp.asarray(a)]
        return (block, cp.ascontiguousarray(block.T)) if return_cm else block

    monkeypatch.setattr(resident, "_fe_materialise_block_gpu", fake_materialise)
    chunk_state = {
        "resolved_cols": {1: cols[:, 1]},
        "tv_gpu": cp.asarray(cols),
        "defer_meta": (np.arange(3), np.arange(3), np.zeros(3, dtype=np.int64)),
    }
    got = steps._batched_abs_corr(chunk_state, cols, [0, 1, 2], y, np.isfinite(y))
    assert got is not None and len(got) == 3
    want = [abs(np.corrcoef(cols[:, j].astype(np.float64), y.astype(np.float64))[0, 1]) for j in range(3)]
    np.testing.assert_allclose(np.asarray(got, dtype=np.float64), want, rtol=1e-4, atol=1e-6)
