"""Test-side resets for the module-level caches of two GPU feature-selection kernels.

Each cache outlives a single call, so a test that fills it leaks state into the next test. The fixtures here swap the
cache for an empty one with ``monkeypatch`` and restore the original afterwards.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def reset_long_strata_cache(monkeypatch):
    """Replace the long-strata buffer cache with an empty list for the duration of one test."""
    from mlframe.feature_selection.filters import _cmi_null_strata_wide_gpu as mod

    monkeypatch.setattr(mod, "_LONG_CACHE", [])
    return mod


@pytest.fixture
def reset_maxt_kernel_cache(monkeypatch):
    """Replace the max-T kernel cache with an empty dict for the duration of one test."""
    from mlframe.feature_selection.filters import _family_maxt_cuda_bits as mod

    monkeypatch.setattr(mod, "_kernels_v4", {})
    return mod


def test_long_strata_cache_starts_empty_under_reset(reset_long_strata_cache):
    """The long-strata cache a test sees is empty, whatever an earlier test left in the module."""
    assert reset_long_strata_cache._LONG_CACHE == []


def test_maxt_kernel_cache_starts_empty_under_reset(reset_maxt_kernel_cache):
    """The max-T kernel cache a test sees is empty, whatever an earlier test compiled."""
    assert reset_maxt_kernel_cache._kernels_v4 == {}
