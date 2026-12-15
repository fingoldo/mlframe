"""The MAD median from the fused ``|M - med|`` column-major kernel equals the subtract / abs / transpose chain bit for bit, and the robust scale and heavy-tail verdicts do not move."""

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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_absdev_cm_equals_abs_of_the_widened_difference(dtype):
    """Every element of the kernel's ``(K, n)`` output is ``|M - med|`` in double at the transposed position."""
    M = _block(dtype)
    med = cp.median(M.astype(cp.float64), axis=0)
    got = ad.absdev_cm(cp, M, med)
    want = cp.ascontiguousarray(cp.abs(M - med).T)
    assert got.dtype == cp.float64 and got.shape == want.shape
    np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(want))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mad_scale_and_heavy_tail_unchanged(monkeypatch, dtype):
    """The MAD median, the robust scale and the heavy-tail mask equal the chain's bit for bit."""
    M = _block(dtype, seed=1)
    med = rb._batched_quantiles(cp, M, [0.5])[0]
    monkeypatch.setenv("MLFRAME_ABSDEV_TRANSPOSE", "0")
    ref_mad = cp.asnumpy(rb._mad_median(cp, M, med))
    ref_scale = cp.asnumpy(rb._gpu_robust_scale_batched(cp, M, med))
    ref_tail = cp.asnumpy(rb._detect_heavy_tail_batched(cp, M))
    monkeypatch.setenv("MLFRAME_ABSDEV_TRANSPOSE", "1")
    np.testing.assert_array_equal(cp.asnumpy(rb._mad_median(cp, M, med)), ref_mad)
    np.testing.assert_array_equal(cp.asnumpy(rb._gpu_robust_scale_batched(cp, M, med)), ref_scale)
    np.testing.assert_array_equal(cp.asnumpy(rb._detect_heavy_tail_batched(cp, M)), ref_tail)


def test_non_contiguous_block_takes_the_chain():
    """A strided block is refused by the kernel (``None``), so the chain serves it with the same values."""
    M = _block(np.float32)[:, ::2]
    med = rb._batched_quantiles(cp, M, [0.5])[0]
    assert ad.absdev_cm(cp, M, med) is None
    np.testing.assert_array_equal(cp.asnumpy(rb._mad_median(cp, M, med)), cp.asnumpy(rb._batched_quantiles(cp, cp.abs(M - med), [0.5])[0]))
