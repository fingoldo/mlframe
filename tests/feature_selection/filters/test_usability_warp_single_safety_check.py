"""The warp backend checks float32 safety once per call: with every input safe it launches float32 without the whole-input double copy, an unsafe target still goes to double, and the
values equal the default rule's."""

from __future__ import annotations

import numpy as np
import pytest

import mlframe.feature_selection.filters.batch_pair_usability_corr_gpu as B


def _cuda_ok() -> bool:
    """Whether numba sees a CUDA device."""
    try:
        from numba import cuda

        return bool(cuda.is_available())
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")


def _inputs(seed: int = 0):
    """A target, 12 float32 operands and 300 pairs."""
    rng = np.random.default_rng(seed)
    n, k = 4000, 12
    return rng.standard_normal(n), rng.standard_normal((k, n)).astype(np.float32), rng.integers(0, k, 300), rng.integers(0, k, 300), np.arange(5)


def test_safe_inputs_skip_the_whole_input_check(monkeypatch):
    """No call to ``_float32_unsafe`` when the per-column check found nothing; the float32 kernel runs."""
    y, ops, pa, pb, f = _inputs()
    seen = []
    real_typed = B._batch_pair_usability_corr_cuda_warp_typed

    def typed(*a):
        """Record the forced float type, then run."""
        seen.append(a[5])
        return real_typed(*a)

    real_unsafe = B._float32_unsafe

    def unsafe(y_, ops_):
        """The target-only check of ``_float32_unsafe_columns`` runs; a whole-input check (with the operands) must not."""
        if np.asarray(ops_).size:
            pytest.fail("whole-input check repeated")
        return real_unsafe(y_, ops_)

    monkeypatch.setattr(B, "_float32_unsafe", unsafe)
    monkeypatch.setattr(B, "_batch_pair_usability_corr_cuda_warp_typed", typed)
    B.batch_pair_usability_corr_cuda_warp(y, ops, pa, pb, f)
    assert seen == [np.float32]


def test_unsafe_target_keeps_the_double_kernel_and_values_match():
    """An offset-heavy target goes to double, as the default rule sends it; both routes give the values the default rule gives."""
    y, ops, pa, pb, f = _inputs(1)
    y_off = y + 1e9
    got = B.batch_pair_usability_corr_cuda_warp(y_off, ops, pa, pb, f)
    want = B._batch_pair_usability_corr_cuda_warp_typed(y_off, ops, pa, pb, f, None)
    np.testing.assert_array_equal(got, want)
    got_safe = B.batch_pair_usability_corr_cuda_warp(y, ops, pa, pb, f)
    np.testing.assert_array_equal(got_safe, B._batch_pair_usability_corr_cuda_warp_typed(y, ops, pa, pb, f, None))


def test_device_safety_check_flags_the_rows_the_host_check_flags():
    """NaN, a large offset and a constant row are flagged on the device exactly as on the host."""
    rng = np.random.default_rng(2)
    y = rng.standard_normal(5000)
    ops = rng.standard_normal((10, 5000)).astype(np.float32)
    ops[2, ::7] = np.nan
    ops[5] += 1e7
    ops[8] = 3.0
    dev = B._float32_unsafe_columns_device(y, ops)
    host = B._float32_unsafe_columns(y, ops)
    assert dev is not None
    assert dev[0] == host[0]
    np.testing.assert_array_equal(dev[1], host[1])
    assert set(np.flatnonzero(dev[1])) == {2, 5, 8}


def test_device_safety_check_declines_double_operands():
    """Double operands are left to the host form."""
    y, ops, _pa, _pb, _f = _inputs(3)
    assert B._float32_unsafe_columns_device(y, ops.astype(np.float64)) is None
