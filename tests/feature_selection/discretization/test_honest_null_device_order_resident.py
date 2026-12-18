"""The device honest null keeps the sort order of float32 columns on the device for the bitset acceptance scan and copies back only the rows of the accepted columns, with the
matrices of the host kernel (the order went to the host and back before: 4.9 GB each way in a 100000 x 10000 fit)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _honest_null_accept
from mlframe.feature_selection.filters._analytic_mi_null import _min_expected_cell, analytic_null_min_n
from mlframe.feature_selection.filters._honest_null_device import honest_null_columns_device
from mlframe.feature_selection.filters._mdlp_honest_bycol_njit import honest_null_columns_bycol, permuted_labels


def _gpu():
    """True when a CUDA device answers."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _gpu(), reason="needs a CUDA device")


def _inputs(n, n_perm, seed):
    """Binary target, float32 continuous columns (one informative, one with heavy ties) and fixed-code columns."""
    rng = np.random.default_rng(seed)
    k_cont, k_fixed = 7, 2
    raw = rng.normal(size=(n, k_cont)).astype(np.float32)
    raw[:, 0] = np.round(raw[:, 0] * 3)
    y = rng.integers(0, 2, n).astype(np.int64)
    raw[:, 1] += np.float32(0.35) * (y == 1)
    raw[:, 2] += np.float32(0.2) * (y == 1)
    k = k_cont + k_fixed
    fixed = rng.integers(0, 4, (n, k_fixed)).astype(np.int8)
    is_cont = np.array([True] * k_cont + [False] * k_fixed)
    slot = np.array(list(range(k_cont)) + list(range(k_fixed)), dtype=np.int64)
    qf = np.zeros((k, 3))
    qf[:k_cont] = np.quantile(raw, [0.25, 0.5, 0.75], axis=0).T
    perms = (rng.permutation(n) for _ in range(n_perm))
    y_raw_perm, y_codes_perm = permuted_labels(y, y, perms, n_perm)
    ev = np.sort(rng.choice(n, n * 3 // 5, replace=False)).astype(np.int64)
    return (raw, is_cont, fixed, np.full(k, 4, dtype=np.int64), y_raw_perm, y_codes_perm, 2, 20, 8, 0.05, 100, 0, int(analytic_null_min_n()), float(_min_expected_cell()),
            qf, np.full(k, 3, dtype=np.int64), qf.copy(), np.full(k, 3, dtype=np.int64), ev, slot)


def test_device_order_stays_resident_and_matches_the_host_kernel(monkeypatch):
    """The order reaches the host redo as rows of a device array, and the null matrices equal the host kernel's."""
    monkeypatch.setenv("MLFRAME_HONEST_PRESORT_DEVICE", "1")
    args = _inputs(30000, 64, seed=11)  # 64 permutations: some permuted root splits are accepted, so the redo reads order rows
    seen = []
    real_rows, real_full = _honest_null_accept.host_order_rows, _honest_null_accept.host_order

    def rows(cp_, order, slots):
        """Record the kind of order the redo asked for."""
        seen.append(("rows", type(order).__module__.split(".")[0], int(np.unique(slots).size)))
        return real_rows(cp_, order, slots)

    monkeypatch.setattr(_honest_null_accept, "host_order_rows", rows)
    monkeypatch.setattr(_honest_null_accept, "host_order", lambda cp_, order: seen.append(("full",)) or real_full(cp_, order))
    host = honest_null_columns_bycol(*args, np.zeros(args[0].shape, dtype=bool))
    dev = honest_null_columns_device(*args, np.zeros(args[0].shape, dtype=bool))
    assert dev is not None
    pairs = list(zip(host, dev))
    assert pairs
    for a, b in pairs:
        assert np.allclose(a, b, rtol=0, atol=1e-12)
    assert ("full",) not in seen  # the bitset scan read the device order: no whole-order copy to the host
    assert seen and seen[0][0] == "rows" and seen[0][1] == "cupy" and 0 < seen[0][2] <= 7


def test_host_order_rows_fills_only_the_asked_rows():
    """Asked rows equal the device order's rows; a host order comes back as it is."""
    import cupy as cp

    rng = np.random.default_rng(0)
    h = rng.integers(0, 1000, (6, 50)).astype(np.int32)
    got = _honest_null_accept.host_order_rows(cp, cp.asarray(h), np.array([4, 1, 4]))
    np.testing.assert_array_equal(got[[1, 4]], h[[1, 4]])
    assert _honest_null_accept.host_order_rows(cp, h, np.array([0])) is h
    np.testing.assert_array_equal(_honest_null_accept.host_order(cp, cp.asarray(h)), h)


def test_presort_device_order_equals_the_host_order():
    """The composite-key presort gives the same order and tie flags on the device as on the host."""
    import cupy as cp

    from mlframe.feature_selection.filters._honest_null_presort_gpu import presort_and_ties_gpu

    rng = np.random.default_rng(1)
    raw = np.round(rng.normal(size=(5000, 9)) * 4).astype(np.float32)
    o_host, t_host = presort_and_ties_gpu(raw)
    o_dev, t_dev = presort_and_ties_gpu(raw, device_order=True)
    assert isinstance(o_dev, cp.ndarray) and isinstance(o_host, np.ndarray)
    np.testing.assert_array_equal(cp.asnumpy(o_dev), o_host)
    assert isinstance(t_dev, cp.ndarray)  # the tie flags stay on the device with the order: the acceptance makes its valid-cut words and tied runs there
    np.testing.assert_array_equal(cp.asnumpy(t_dev), t_host)


def test_exact_groups_device_order_equals_the_host_order():
    """A double-precision block with float32-exact and double-only columns (the block of a frame with a median-filled column) gives the same order and tie flags on the device as on the host."""
    import cupy as cp

    from mlframe.feature_selection.filters._honest_null_presort_gpu import presort_and_ties_gpu

    rng = np.random.default_rng(2)
    raw = np.round(rng.normal(size=(5000, 8)) * 4).astype(np.float32).astype(np.float64)
    raw[:, 3] += rng.normal(size=5000) * 1e-9  # not exact in float32
    raw[:, 6] = rng.normal(size=5000)
    o_host, t_host = presort_and_ties_gpu(raw)
    o_dev, t_dev = presort_and_ties_gpu(raw, device_order=True)
    assert isinstance(o_dev, cp.ndarray)
    np.testing.assert_array_equal(cp.asnumpy(o_dev), o_host)
    assert isinstance(t_dev, cp.ndarray)  # the tie flags stay on the device with the order: the acceptance makes its valid-cut words and tied runs there
    np.testing.assert_array_equal(cp.asnumpy(t_dev), t_host)
