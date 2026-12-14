"""GPU_INFRA_B-7 fix (mrmr_audit_2026-07-22): the coalesced tiled-transpose kernel family (_transpose_to_cm/_transpose_cm_to_rm/transpose_codes_to_cm) had no
isolated/direct unit test anywhere in the suite -- coverage was indirect only, via whatever K/n shapes the canonical GPU fit / parity tests happen to exercise
end-to-end. This pins non-multiple-of-32 K/n shapes (plus K=1, n=1) directly against cp.ascontiguousarray(x.T) for both directions and f32/f64/int8/int16
dtypes.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

try:
    cp.cuda.runtime.getDeviceCount()
    _HAVE_CUDA_DEVICE = True
except Exception:
    _HAVE_CUDA_DEVICE = False

pytestmark = pytest.mark.skipif(not _HAVE_CUDA_DEVICE, reason="no CUDA device")

from mlframe.feature_selection.filters._gpu_resident_select_kernels import (
    _transpose_cm_to_rm,
    _transpose_to_cm,
    transpose_codes_to_cm,
)

_SHAPES = [(1, 1), (33, 1), (1, 33), (37, 65), (1000, 7)]


@pytest.mark.parametrize("n,K", _SHAPES)
@pytest.mark.parametrize("dtype", [cp.float32, cp.float64])
def test_transpose_to_cm_matches_reference(n, K, dtype):
    """(n, K) -> (K, n) forward transpose matches cp.ascontiguousarray(x.T) for non-multiple-of-32 shapes."""
    rng = np.random.default_rng(0)
    x = cp.asarray(rng.normal(size=(n, K)).astype(dtype))
    got = _transpose_to_cm(x)
    expected = cp.ascontiguousarray(x.T)
    assert got.shape == (K, n)
    cp.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("K,n", _SHAPES)
def test_transpose_cm_to_rm_matches_reference(K, n):
    """(K, n) -> (n, K) inverse transpose matches cp.ascontiguousarray(x.T) for non-multiple-of-32 shapes."""
    rng = np.random.default_rng(0)
    x = cp.asarray(rng.normal(size=(K, n)).astype(cp.float32))
    got = _transpose_cm_to_rm(x)
    expected = cp.ascontiguousarray(x.T)
    assert got.shape == (n, K)
    cp.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("n,K", _SHAPES)
@pytest.mark.parametrize("dtype", [cp.int8, cp.int16])
def test_transpose_codes_to_cm_matches_reference(n, K, dtype):
    """Int-codes (n, K) -> (K, n) transpose matches cp.ascontiguousarray(x.T) for non-multiple-of-32 shapes."""
    rng = np.random.default_rng(0)
    iinfo = np.iinfo(dtype)
    x = cp.asarray(rng.integers(0, min(iinfo.max, 20), size=(n, K)).astype(dtype))
    got = transpose_codes_to_cm(x)
    expected = cp.ascontiguousarray(x.T)
    assert got.shape == (K, n)
    cp.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(1000, 7), (2049, 33), (37, 65)])
def test_the_streamed_upload_equals_the_whole_block_transpose(shape, dtype):
    """``upload_to_cm`` with chunks of a few rows writes the same bytes as uploading the whole block and transposing it (rows not a multiple of the chunk included)."""
    from mlframe.feature_selection.filters._gpu_resident_select_kernels import upload_to_cm

    x = np.random.default_rng(1).standard_normal(shape).astype(dtype)
    want = cp.asnumpy(_transpose_to_cm(cp.asarray(x)))
    got = upload_to_cm(cp, x, chunk_bytes=int(np.dtype(dtype).itemsize) * shape[1] * 100)
    assert got.shape == (shape[1], shape[0]) and got.flags.c_contiguous
    np.testing.assert_array_equal(cp.asnumpy(got), want)


def test_the_streamed_upload_fits_a_pool_the_whole_block_upload_does_not():
    """Under a pool limit of one and a half blocks the whole-block upload (block plus its transpose) runs out of memory and the streamed one (output plus a chunk) does not."""
    from mlframe.feature_selection.filters._gpu_resident_select_kernels import upload_to_cm

    x = np.random.default_rng(2).standard_normal((40000, 100)).astype(np.float32)  # 16 MB
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        pool.set_limit(size=int(1.5 * x.nbytes))
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            _transpose_to_cm(cp.asarray(x))
        pool.free_all_blocks()
        got = upload_to_cm(cp, x, chunk_bytes=1 << 20)
        assert got.shape == (100, 40000)
        np.testing.assert_array_equal(cp.asnumpy(got), x.T)
        del got
    pool.free_all_blocks()
