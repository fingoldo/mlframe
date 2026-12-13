"""Stacked-discovery no-win warning.

``use_stacked_discovery`` / ``use_stacked_discovery_residual`` have a measured
no-win (src/mlframe/feature_selection/_benchmarks/bench_stacked_discovery_default_flip.py). The config validator
warns when either is enabled so callers know the flag does not help on benchmarks.
"""

from __future__ import annotations

import warnings

import pytest

from mlframe.training.configs import CompositeTargetDiscoveryConfig


def test_warns_when_use_stacked_discovery_true():
    """Warns when use stacked discovery true."""
    with pytest.warns(UserWarning, match="no measurable improvement"):
        CompositeTargetDiscoveryConfig(use_stacked_discovery=True)


def test_warns_when_use_stacked_discovery_residual_true():
    """Warns when use stacked discovery residual true."""
    with pytest.warns(UserWarning, match="no measurable improvement"):
        CompositeTargetDiscoveryConfig(use_stacked_discovery_residual=True)


def test_no_warning_when_both_false():
    """No warning when both false."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg = CompositeTargetDiscoveryConfig(use_stacked_discovery=False, use_stacked_discovery_residual=False)
    assert cfg.use_stacked_discovery is False
    assert cfg.use_stacked_discovery_residual is False
