"""Chunked shuffles of the DCD nulls: blocks of seeds cover every seed once, and a block of shuffles equals the same rows of the one big matrix."""

import numpy as np

from mlframe.feature_selection.filters._dynamic_cluster_discovery._dcd_swap_null import _parallel_shuffles, shuffle_seed_chunks


def test_chunks_cover_all_seeds_in_order_and_respect_the_byte_cap():
    """Every seed appears once, in order, and a block stays within the byte cap."""
    seeds = np.arange(199, dtype=np.int64)
    blocks = list(shuffle_seed_chunks(seeds, 500_000, 8))
    assert np.array_equal(np.concatenate(blocks), seeds)
    assert len(blocks) > 1
    assert all(b.shape[0] * 500_000 * 8 <= 128 * 1024 * 1024 or b.shape[0] == 8 for b in blocks)


def test_block_rows_equal_rows_of_the_full_matrix():
    """Shuffling by blocks of seeds gives the rows of the one big matrix, each still a permutation of the column."""
    rng = np.random.default_rng(0)
    base = rng.integers(0, 12, 3000).astype(np.int64)
    seeds = rng.integers(0, 2**31 - 1, size=40, dtype=np.int64)
    full = _parallel_shuffles(base, seeds)
    stacked = np.vstack([_parallel_shuffles(base, c) for c in (seeds[:8], seeds[8:25], seeds[25:])])
    assert np.array_equal(full, stacked)
    assert all(np.array_equal(np.sort(r), np.sort(base)) for r in full[:5])
