"""The order-preserving 64-bit key of the device bootstrap walk comes from one elementwise launch and equals the cupy chain it replaces, signed zeros, infinities and NaN included."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

pytestmark = pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")


def _chain(cp, x):
    """The reference: add +0.0, then the sign-dependent bit flip of the float's bits, zero-extended to 64 bits."""
    xd = x + np.float32(0.0)
    bits = xd.view(cp.uint32)
    return cp.where(bits >> 31 == 1, ~bits, bits | np.uint32(0x80000000)).astype(cp.uint64)


def test_mono_key_equals_the_chain_and_keeps_the_order():
    """Bit-equal keys on special and random values; sorting by key sorts the finite values, and -0.0 / +0.0 share a key."""
    import cupy as cp

    from mlframe.feature_selection.filters._bootstrap_rank_mi_gpu import _mono_key_kernel

    rng = np.random.default_rng(9)
    special = np.array([-0.0, 0.0, np.inf, -np.inf, np.nan, 1e-45, -1e-45, 3.4e38, -3.4e38, 1.0, -1.0], dtype=np.float32)
    host = np.concatenate([special, (rng.standard_normal(5000) * 10.0 ** rng.integers(-30, 30, 5000)).astype(np.float32)]).reshape(-1, 1).repeat(3, axis=1)
    x = cp.asarray(np.ascontiguousarray(host.T))
    got = _mono_key_kernel(cp)(x)
    assert got.dtype == cp.uint64
    np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(_chain(cp, x)))
    keys = cp.asnumpy(got[0])
    # adding +0.0 flushes subnormals to zero on the device (the chain did the same), so they share the zero key; the order holds over the normal values
    normal = np.isfinite(host[:, 0]) & ((np.abs(host[:, 0]) >= np.finfo(np.float32).tiny) | (host[:, 0] == 0))
    vals = host[normal, 0]
    order = np.argsort(keys[normal], kind="stable")
    assert np.all(np.diff(vals[order]) >= 0)
    assert keys[0] == keys[1] == keys[5] == keys[6]  # -0.0, +0.0 and the two subnormals


def test_distinct_walk_builds_its_keys_with_the_kernel(monkeypatch):
    """The device walk builds its packed sort keys with the one-launch kernel for every column block it scores, and its MI equals the host walk's."""
    from mlframe.feature_selection.filters import _bootstrap_rank_mi_gpu as g
    from mlframe.feature_selection.filters import _bootstrap_rank_mi_njit as H

    calls = []
    real, real_flag = g._pack_key_kernel, g._pack_key_flag_kernel

    def spy(cp_mod):
        """Count the key-kernel fetches."""
        calls.append(1)
        return real(cp_mod)

    def spy_flag(cp_mod):
        """Count the fetches of the key kernel that also flags non-finite columns (the walk's packed route)."""
        calls.append(1)
        return real_flag(cp_mod)

    monkeypatch.setattr(g, "_pack_key_kernel", spy)
    monkeypatch.setattr(g, "_pack_key_flag_kernel", spy_flag)
    rng = np.random.default_rng(10)
    n = 2000
    arr = rng.standard_normal((n, 6)).astype(np.float32)
    y = (arr[:, 0] + 0.5 * rng.standard_normal(n) > 0).astype(np.int64)
    reps = [np.sort(rng.integers(0, n, int(0.8 * n))) for _ in range(8)]
    prep = H._resample_tables(reps, y, n, 8, True)
    got = g.distinct_walk_gpu(arr, prep, 8)
    assert got is not None and calls
    mi, done = got
    assert done.all()
    host_mi, _ok = H.bootstrap_rank_mi(arr, y, reps, 8, try_tied_device=False)
    np.testing.assert_allclose(mi, host_mi, rtol=0, atol=1e-12)


def test_packed_sort_equals_the_chain():
    """The packed key built and unpacked in one launch each gives the row order and tie flags of the shift / or chain, on a block with ties and signed zeros."""
    import cupy as cp

    from mlframe.feature_selection.filters._bootstrap_rank_mi_gpu import _sorted_block_packed
    from mlframe.feature_selection.filters._device_sort_safe import device_sort

    rng = np.random.default_rng(12)
    width, n = 9, 3001
    host = np.round(rng.standard_normal((width, n)), 2).astype(np.float32)  # many ties
    host[2, ::7] = -0.0
    host[2, 1::7] = 0.0
    xd = cp.asarray(host)
    ord32, tie = _sorted_block_packed(cp, xd, width, n)
    row_bits = max(1, (n - 1).bit_length())
    mono = _chain(cp, xd)
    key = (cp.arange(width, dtype=cp.uint64)[:, None] << np.uint64(32 + row_bits)) | (mono << np.uint64(row_bits)) | cp.arange(n, dtype=cp.uint64)[None, :]
    srt = device_sort(key.ravel())
    want_ord = (srt & np.uint64((1 << row_bits) - 1)).astype(cp.int32).reshape(width, n)
    upper = srt >> np.uint64(row_bits)
    want_tie = cp.zeros(width * n, dtype=cp.uint8)
    want_tie[:-1] = (upper[1:] == upper[:-1]).astype(cp.uint8)
    np.testing.assert_array_equal(cp.asnumpy(ord32), cp.asnumpy(want_ord))
    np.testing.assert_array_equal(cp.asnumpy(tie), cp.asnumpy(want_tie.reshape(width, n)))
    assert int(tie.sum()) > 0
