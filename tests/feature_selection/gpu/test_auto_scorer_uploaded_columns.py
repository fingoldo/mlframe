"""The auto scorer cuts resamples of untagged columns from one upload; the cut and its read-back equal the host gather."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _orth_auto_scorer_fe as m


def test_cut_and_readback_equal_host_gather() -> None:
    """``_cut_uploaded`` then ``_host_block_of_device`` give the stacked host gather of the same rows."""
    rng = np.random.default_rng(0)
    cols = [rng.normal(size=500).astype(np.float32) for _ in range(6)]
    idx = rng.integers(0, 500, size=300)
    up = cp.empty((6, 500), dtype=cp.float32)
    for j, c in enumerate(cols):
        up[j] = cp.asarray(c)
    dev = m._cut_uploaded(up, idx)
    host = m._host_block_of_device(dev)
    want = np.stack([c[idx] for c in cols], axis=1)
    assert host.shape == want.shape and host.flags.c_contiguous
    assert np.array_equal(host, want)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("k,n", [(7, 1000), (1, 513), (64, 37)])
def test_the_host_copy_of_a_resident_block_is_its_transpose_read_back_in_chunks(monkeypatch, dtype, k, n):
    """The host copy of a ``(k, n)`` resident resample block is its ``(n, k)`` C-order transpose, also when a chunk is a few rows and the last one is short."""
    rng = np.random.default_rng(k * n)
    dev = cp.asarray(rng.standard_normal((k, n)).astype(dtype))
    want = np.ascontiguousarray(cp.asnumpy(dev).T)
    for chunk_bytes in (m._READBACK_CHUNK_BYTES, 3 * k * np.dtype(dtype).itemsize, 1):
        monkeypatch.setattr(m, "_READBACK_CHUNK_BYTES", chunk_bytes)
        got = m._host_block_of_device(dev)
        assert got.dtype == want.dtype and got.flags.c_contiguous
        np.testing.assert_array_equal(got, want)
