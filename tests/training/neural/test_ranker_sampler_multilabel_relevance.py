"""Ranker sampler keeps multilabel queries whose labels differ even when their row sums coincide."""

from __future__ import annotations

import numpy as np

from mlframe.training.neural._ranker_sampler import GroupBatchSampler


def test_mixed_sign_multilabel_query_is_kept():
    """Rows [1,-1] and [0,0] both sum to 0 yet differ, so the query stays trainable."""
    groups = np.array([0, 0, 1, 1])
    rel = np.array([[1, -1], [0, 0], [2, 2], [2, 2]])
    sampler = GroupBatchSampler(groups, rel, shuffle=False)
    assert len(sampler._query_slices) == 1
    assert sorted(sampler._query_slices[0].tolist()) == [0, 1]


def test_constant_1d_query_is_skipped():
    """A query with one distinct relevance value is dropped."""
    sampler = GroupBatchSampler(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 2]), shuffle=False)
    assert [s.tolist() for s in sampler._query_slices] == [[2, 3]]
