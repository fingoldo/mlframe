"""Tests for tie handling in rank weights and for the logged GPU-propagation fallback."""

import logging

import numpy as np

from mlframe.data_valuation import _mc_sampling
from mlframe.data_valuation._weights import valuation_sample_weight


def test_rank_weights_tied_values_share_one_weight():
    """Rows with identical valuation get identical weight regardless of row position."""
    w = valuation_sample_weight(np.array([0.0, 0.0, 0.0, 0.1]), mode="rank")
    assert w[0] == w[1] == w[2]
    assert w[3] > w[0]


def test_resident_propagation_failure_logged_at_warning(monkeypatch, caplog):
    """A GPU-resident failure falls back to the host path and leaves a WARNING naming the exception."""
    from mlframe.data_valuation import _propagate_gpu_ktc

    def boom(*a, **k):
        """Simulate an OOM."""
        raise MemoryError("oom")

    monkeypatch.setattr(_propagate_gpu_ktc, "propagate_use_resident", boom)
    rng = np.random.default_rng(0)
    with caplog.at_level(logging.WARNING, logger=_mc_sampling.logger.name):
        out = _mc_sampling.propagate_subsample_values(rng.random((20, 3)), rng.random((5, 3)), rng.random(5), k=1)
    assert out.shape == (20,)
    assert any("MemoryError" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)
