"""A legacy orth recipe replayed without a stored nan_fill warns that NaN filling depends on the batch."""

import logging

import numpy as np

from mlframe.feature_selection.filters.engineered_recipes import _orth_basis_recipes as m
from mlframe.utils.log_throttle import reset_throttle_counts


def test_batch_fill_warns_and_returns_batch_mean(caplog):
    """The fallback fill is the finite mean of the batch and a WARNING is emitted."""
    reset_throttle_counts()
    vals = np.array([1.0, np.nan, 3.0])
    with caplog.at_level(logging.WARNING):
        fill = m._batch_nan_fill(vals, np.isfinite(vals), "orth_univariate")
    assert fill == 2.0
    assert any(r.levelno == logging.WARNING and "nan_fill" in r.getMessage() for r in caplog.records)
