"""The fused ``|M - med|`` column-major kernel: in the block's own type, stored in the criterion dtype; bit for bit the chain under a double criterion dtype, the same MAD to float32 rounding and the
same heavy-tail verdicts under the float32 default."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _absdev_transpose_gpu as ad
from mlframe.feature_selection.filters import _gpu_resident_basis as rb


def _block(dtype, n=3001, k=45, seed=0):
    """Heavy- and light-tailed columns, a constant one and an offset one."""
    r = np.random.default_rng(seed)
    m = r.standard_normal((n, k))
    m[:, ::3] = r.standard_t(1.5, size=(n, (k + 2) // 3))
    m[:, 4] = 2.0
    m[:, 5] += 1e5
    return cp.asarray(m.astype(dtype))


def _crit(monkeypatch, dtype):
    """Pin the criterion dtype the kernel reads."""
    from mlframe.feature_selection.filters._fe_gpu_batch import _devices

    monkeypatch.setattr(_devices, "crit_float_dtype", lambda: cp.dtype(dtype).type)


def test_double_block_double_crit_is_the_chain_bit_for_bit(monkeypatch):
    """A double block under a double criterion dtype: every element is ``cp.abs(M - med)`` at the transposed position, and the MAD median is the chain's."""
    _crit(monkeypatch, np.float64)
    M = _block(np.float64)
    med = rb._batched_quantiles(cp, M, [0.5])[0]
    got = ad.absdev_cm(cp, M, med)
    assert got.dtype == cp.float64
    np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(cp.ascontiguousarray(cp.abs(M - med).T)))
    monkeypatch.setenv("MLFRAME_ABSDEV_TRANSPOSE", "0")
    ref = cp.asnumpy(rb._mad_median(cp, M, med))
    monkeypatch.setenv("MLFRAME_ABSDEV_TRANSPOSE", "1")
    np.testing.assert_array_equal(cp.asnumpy(rb._mad_median(cp, M, med)), ref)


def test_float_block_float_crit_is_single_precision(monkeypatch):
    """A float32 block under the float32 default: float32 output equal to the float32 difference with the median narrowed once (no double arithmetic)."""
    _crit(monkeypatch, np.float32)
    M = _block(np.float32)
    med = rb._batched_quantiles(cp, M, [0.5])[0]
    got = ad.absdev_cm(cp, M, med)
    assert got.dtype == cp.float32
    np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(cp.ascontiguousarray(cp.abs(M - med.astype(cp.float32)).T)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mad_scale_and_heavy_tail_agree_under_float_crit(monkeypatch, dtype):
    """Under the float32 criterion dtype: the MAD median and the robust scale agree with the double chain to float32 rounding, and the heavy-tail mask is the same."""
    _crit(monkeypatch, np.float32)
    M = _block(dtype, seed=1)
    med = rb._batched_quantiles(cp, M, [0.5])[0]
    monkeypatch.setenv("MLFRAME_ABSDEV_TRANSPOSE", "0")
    ref_mad = cp.asnumpy(rb._mad_median(cp, M, med))
    ref_scale = cp.asnumpy(rb._gpu_robust_scale_batched(cp, M, med))
    ref_tail = cp.asnumpy(rb._detect_heavy_tail_batched(cp, M))
    monkeypatch.setenv("MLFRAME_ABSDEV_TRANSPOSE", "1")
    np.testing.assert_allclose(cp.asnumpy(rb._mad_median(cp, M, med)), ref_mad, rtol=2e-7, atol=1e-12)
    np.testing.assert_allclose(cp.asnumpy(rb._gpu_robust_scale_batched(cp, M, med)), ref_scale, rtol=2e-7, atol=1e-12)
    np.testing.assert_array_equal(cp.asnumpy(rb._detect_heavy_tail_batched(cp, M)), ref_tail)


def test_non_contiguous_block_takes_the_chain():
    """A strided block is refused by the kernel (``None``), so the chain serves it with the same values."""
    M = _block(np.float32)[:, ::2]
    med = rb._batched_quantiles(cp, M, [0.5])[0]
    assert ad.absdev_cm(cp, M, med) is None
    np.testing.assert_array_equal(cp.asnumpy(rb._mad_median(cp, M, med)), cp.asnumpy(rb._batched_quantiles(cp, cp.abs(M - med), [0.5])[0]))
