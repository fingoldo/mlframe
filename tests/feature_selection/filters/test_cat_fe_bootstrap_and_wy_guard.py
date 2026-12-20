"""Cat-FE bootstrap replicate draws are independent across pairs sharing a column, and the Westfall-Young memory guard follows the code dtype."""

import numpy as np

from mlframe.feature_selection.filters import _cat_post_refine as post_refine
from mlframe.feature_selection.filters._cat_interactions_step_stages import _wy_buffer_fits
from mlframe.feature_selection.filters.cat_interactions import CatFEConfig


def test_pairs_sharing_a_column_draw_different_resamples() -> None:
    """Two pairs with identical columns and the same second column must not get identical bootstrap CIs."""
    rng = np.random.default_rng(0)
    n = 400
    a = rng.integers(0, 4, n).astype(np.int32)
    data = np.stack([a, a.copy(), rng.integers(0, 4, n).astype(np.int32)], axis=1)
    y = ((a + data[:, 2]) % 2).astype(np.int32)
    freqs = np.bincount(y).astype(np.float64) / n
    nbins = np.array([4, 4, 4], dtype=np.int64)
    cfg = CatFEConfig(bootstrap_ci_n_replicates=8)
    ci = post_refine._bootstrap_ii_cis(data, np.array([0, 1]), np.array([2, 2]), np.array([0, 1]), nbins, y, freqs, cfg, np.int32, 0)
    assert set(ci) == {(0, 2), (1, 2)}
    assert ci[(0, 2)] != ci[(1, 2)]


def test_wy_guard_counts_the_buffer_in_the_caller_dtype() -> None:
    """4950 pairs x 25000 rows fit as int32 (495 MB) but not as int64 (990 MB)."""
    assert _wy_buffer_fits(4950, 25000, np.int32)
    assert not _wy_buffer_fits(4950, 25000, np.int64)
