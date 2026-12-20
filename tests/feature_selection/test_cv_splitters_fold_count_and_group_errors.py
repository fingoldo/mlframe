"""Splitter contracts: the real fold count of GroupTimeSeriesSplit and the explicit error for a single-group fallback."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection._cv_splitters import GroupTimeSeriesSplit, TimestampOrderedSplit


def test_get_n_splits_with_groups_reports_the_folds_actually_yielded() -> None:
    """A gap that consumes the early train blocks drops folds; get_n_splits(groups=...) must say so."""
    groups = np.repeat(np.arange(6), 3)
    splitter = GroupTimeSeriesSplit(n_splits=5, gap=2)
    yielded = list(splitter.split(groups=groups))
    assert len(yielded) == 3
    assert splitter.get_n_splits(groups=groups) == len(yielded)
    assert splitter.get_n_splits() == 5


def test_single_group_fallback_raises_a_message_about_groups() -> None:
    """One distinct group cannot be group-isolated: raise about groups, not sklearn's n_splits=1 error."""
    splitter = TimestampOrderedSplit(n_splits=5)
    with pytest.raises(ValueError, match="distinct"):
        list(splitter.split(np.zeros((10, 2)), groups=np.zeros(10, dtype=int)))
