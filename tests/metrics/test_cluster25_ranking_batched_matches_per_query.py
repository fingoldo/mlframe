"""25-F51: the batched per-group summary agrees with the per-query NDCG / MAP / MRR helpers on every group."""

import numpy as np

from mlframe.metrics import ranking as rk


def test_summary_one_group_matches_per_query_helpers():
    """Test summary one group matches per query helpers."""
    rng = np.random.default_rng(3)
    eval_ks = np.array([1, 3, 5, 50], dtype=np.int64)
    for trial in range(40):
        n = int(rng.integers(1, 30))
        y_t = rng.integers(0, 4, size=n).astype(np.float64)
        if trial % 5 == 0:
            y_t[:] = 0.0
        y_sc = rng.normal(size=n)
        ndcg_row = np.full(eval_ks.size, np.nan)
        map_row = np.full(eval_ks.size, np.nan)
        mrr = rk._summary_one_group(y_t, y_sc, eval_ks, ndcg_row, map_row)
        for j, k in enumerate(eval_ks):
            np.testing.assert_allclose(ndcg_row[j], rk._ndcg_one_query(y_t, y_sc, int(k)), equal_nan=True, rtol=1e-12)
            np.testing.assert_allclose(map_row[j], rk._map_one_query(y_t, y_sc, int(k)), equal_nan=True, rtol=1e-12)
        np.testing.assert_allclose(mrr, rk._mrr_one_query(y_t, y_sc), equal_nan=True, rtol=1e-12)
