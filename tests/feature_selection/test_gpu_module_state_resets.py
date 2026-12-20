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


@pytest.fixture
def reset_pack_kernels(monkeypatch):
    """Replace the packed-sort kernel cache with an empty dict for the duration of one test."""
    from mlframe.feature_selection.filters import _device_sort_safe as mod

    monkeypatch.setattr(mod, "_PACK_KERNELS", {})
    return mod


@pytest.fixture
def reset_code_operand_memo(monkeypatch):
    """Replace the memo of the resident code operands with an empty dict for the duration of one test."""
    from mlframe.feature_selection.filters import _fe_resident_operands as mod

    monkeypatch.setattr(mod, "_CODE_OPERAND_MEMO", {})
    return mod


@pytest.fixture
def reset_permutation_bias_memo(monkeypatch):
    """Replace the memo of the permutation bias with an empty dict for the duration of one test."""
    from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_gates as mod

    monkeypatch.setattr(mod, "_PERMUTATION_BIAS_MEMO", {})
    return mod


def test_pack_kernels_are_built_once_under_concurrent_first_calls(reset_pack_kernels):
    """Eight threads asking for the kernels of one cupy module at once compile them once and all get the same pair."""
    import threading

    built = []

    class _FakeCupy:
        """A cupy stand-in whose kernel factory counts its calls."""

        def ElementwiseKernel(self, *args):
            """Count the build and hand back a placeholder kernel."""
            built.append(args[-1])
            return object()

    cp = _FakeCupy()
    got = []
    threads = [threading.Thread(target=lambda: got.append(reset_pack_kernels._pack_kernels(cp))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(got) == 8
    assert len(built) == 2
    assert all(g is got[0] for g in got)


def test_permutation_bias_memo_returns_the_computed_value_and_stores_one_entry(reset_permutation_bias_memo):
    """The second call of one input is a memo hit with the same value; the memo holds a single entry for it."""
    import numpy as np

    rng = np.random.default_rng(0)
    codes = rng.integers(0, 5, 400)
    y = rng.integers(0, 3, 400)
    first = reset_permutation_bias_memo.permutation_mi_bias(codes, y, reps=4)
    second = reset_permutation_bias_memo.permutation_mi_bias(codes, y, reps=4)
    assert first == second
    assert first > 0.0
    assert len(reset_permutation_bias_memo._PERMUTATION_BIAS_MEMO) == 1


def test_code_operand_memo_starts_empty_and_is_guarded_by_a_lock(reset_code_operand_memo):
    """The memo a test sees is empty, whatever an earlier test left; it has its own lock."""
    assert reset_code_operand_memo._CODE_OPERAND_MEMO == {}
    assert hasattr(reset_code_operand_memo._CODE_OPERAND_MEMO_LOCK, "acquire")
