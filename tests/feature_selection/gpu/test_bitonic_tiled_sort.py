"""The shared-memory tiled bitonic sort gives the same bits as the global-stage network, and the rows come out ascending."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device", allow_module_level=True)
except Exception:
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters._gpu_bitonic_rank import pad_rows, sort_rows, sort_rows_global


@pytest.mark.parametrize("length", [5, 100, 1000, 10000])
def test_tiled_sort_is_bit_identical_to_global_network(length):
    """For every row length the tiled network returns the global network's bits, and each row is ascending over its valid length."""
    rng = np.random.default_rng(length)
    rows = [rng.standard_normal(length) for _ in range(9)]
    A, _, N = pad_rows(cp, rows)
    ref = cp.asnumpy(sort_rows_global(cp, A, N))
    B, _, N2 = pad_rows(cp, rows)
    got = cp.asnumpy(sort_rows(cp, B, N2))
    np.testing.assert_array_equal(got, ref)
    assert (np.diff(got[:, :length], axis=1) >= 0).all()


@pytest.mark.parametrize("length", [5, 1000, 10000])
def test_tiled_u64_sort_is_bit_identical_to_global_network(length):
    """The uint64 tiled network returns the global network's bits on packed keys."""
    from mlframe.feature_selection.filters._gpu_bitonic_rank import sort_u64_rows, sort_u64_rows_global

    rng = np.random.default_rng(1000 + length)
    rows = [rng.integers(0, 2**63, length, dtype=np.uint64) for _ in range(9)]
    A, _, N = pad_rows(cp, [r.astype(np.float64) for r in rows])
    A = A.astype(cp.uint64)
    ref = cp.asnumpy(sort_u64_rows_global(cp, A.copy(), N))
    got = cp.asnumpy(sort_u64_rows(cp, A.copy(), N))
    np.testing.assert_array_equal(got, ref)
