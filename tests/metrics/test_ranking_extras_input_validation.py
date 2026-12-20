"""Ranking metrics must reject mismatched group-id lengths and a non-positive ERR ``max_grade`` instead of scoring silently."""

import numpy as np
import pytest

from mlframe.metrics._ranking_extras import dcg_at_k, expected_reciprocal_rank, hit_at_k, precision_at_k

Y = np.array([1.0, 0.0, 1.0, 0.0])
S = np.array([0.9, 0.1, 0.8, 0.2])


@pytest.mark.parametrize("metric", [dcg_at_k, expected_reciprocal_rank, hit_at_k, precision_at_k])
@pytest.mark.parametrize("groups", [np.array([0, 0, 1]), np.array([0, 0, 1, 1, 2])])
def test_group_ids_length_mismatch_raises(metric, groups):
    """A group-id vector that is shorter or longer than y_true raises ValueError."""
    with pytest.raises(ValueError, match="inconsistent"):
        metric(Y, S, groups)


@pytest.mark.parametrize("max_grade", [0, -1.0])
def test_err_non_positive_max_grade_raises(max_grade):
    """max_grade <= 0 is rejected rather than replaced by 1.0."""
    with pytest.raises(ValueError, match="max_grade"):
        expected_reciprocal_rank(Y, S, np.array([0, 0, 1, 1]), max_grade=max_grade)
