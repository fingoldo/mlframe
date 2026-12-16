"""The device copula MI gives the host kernel's value per column, with continuous, heavily tied, constant and signed-zero columns, at float32 and float64."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _orthogonal_copula_gpu as gpu
from mlframe.feature_selection.filters import _orthogonal_copula_mi_fe as host


def _inputs(n, k, seed, dtype):
    """Columns of several kinds and the 20 bin codes of a target's ranks."""
    r = np.random.default_rng(seed)
    y = r.standard_normal(n)
    cols = r.standard_normal((k, n))
    cols[0] += y  # informative
    cols[1] = np.round(cols[1] * 2)  # ties
    cols[2] = r.integers(0, 4, n)  # four values
    cols[3] = 1.5  # constant
    cols[4] = np.where(r.random(n) < 0.5, 0.0, -0.0)  # signed zeros
    cols = np.ascontiguousarray(cols.astype(dtype))
    ranks = np.argsort(np.argsort(y, kind="stable"), kind="stable") + 1.0
    vi = np.clip(np.floor(ranks / (n + 1.0) * 20).astype(np.int64), 0, 19)
    return cols, vi


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n,k", [(1500, 7), (20000, 9), (40001, 6)])
def test_device_copula_equals_host(n, k, dtype):
    """Per-column copula MI equals the host kernel's (integer joint tables, the same final sum)."""
    cols, vi = _inputs(n, k, 0, dtype)
    want = np.empty(k)
    (host._copula_columns_radix_njit if dtype == np.float32 else host._copula_columns_njit)(cols, vi, 20, want)
    got = gpu.copula_columns_device(cols, vi, 20)
    assert got is not None
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    assert want[0] > want[3]  # the informative column scores above the constant one


def test_public_batch_routes_through_the_device_when_forced(monkeypatch):
    """``_copula_mi_batch`` with the device chosen equals the host path chosen off."""
    r = np.random.default_rng(3)
    n = 6000
    y = r.standard_normal(n)
    X = r.standard_normal((n, 8)).astype(np.float32)
    X[:, 0] += y
    X[:, 1] = np.round(X[:, 1])
    monkeypatch.setattr(gpu, "use_device", lambda n_rows, **_: False)
    want = host._copula_mi_batch(X, y, n_bins=20)
    monkeypatch.setattr(gpu, "use_device", lambda n_rows, **_: True)
    got = host._copula_mi_batch(X, y, n_bins=20)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_resident_block_is_used_by_the_batch_when_the_device_is_chosen(monkeypatch):
    """A caller that already holds the columns on the device gets the same values through ``device_block`` as through the host path."""
    r = np.random.default_rng(4)
    n = 5000
    y = r.standard_normal(n)
    X = r.standard_normal((n, 6)).astype(np.float32)
    X[:, 2] = np.round(X[:, 2])
    monkeypatch.setattr(gpu, "use_device", lambda n_rows, **_: False)
    want = host._copula_mi_batch(X, y, n_bins=20)
    monkeypatch.setattr(gpu, "use_device", lambda n_rows, **_: True)
    got = host._copula_mi_batch(X, y, n_bins=20, device_block=cp.asarray(np.ascontiguousarray(X.T)))
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_device_copula_equals_host_on_independent_seeds(seed, dtype):
    """The device copula MI equals the host kernel on further independent draws, not only the one seed the size grid uses."""
    cols, vi = _inputs(12000, 8, seed, dtype)
    want = np.empty(8)
    (host._copula_columns_radix_njit if dtype == np.float32 else host._copula_columns_njit)(cols, vi, 20, want)
    got = gpu.copula_columns_device(cols, vi, 20)
    assert got is not None
    assert np.allclose(got, want, rtol=1e-12, atol=1e-12, equal_nan=True), (got, want)


@pytest.mark.parametrize("free_bytes", [1 << 22, 1 << 24])
def test_streamed_blocks_equal_the_unblocked_result(monkeypatch, free_bytes):
    """A small free-memory figure forces several column blocks; the streamed result equals the one-block result exactly."""
    cols, vi = _inputs(20000, 9, 0, np.float32)
    whole = gpu.copula_columns_device(cols, vi, 20)
    monkeypatch.setattr(gpu, "device_room", lambda cp: free_bytes)
    streamed = gpu.copula_columns_device(cols, vi, 20)
    assert whole is not None and streamed is not None
    np.testing.assert_array_equal(streamed, whole)


def test_device_fault_falls_back_to_none(monkeypatch):
    """A failing device call returns None (the caller runs the host kernel) instead of ending the request."""
    cols, vi = _inputs(2000, 6, 0, np.float32)

    def broken(cp):
        """Stand-in for a device that cannot report its free memory."""
        raise RuntimeError("no device memory figure")

    monkeypatch.setattr(gpu, "device_room", broken)
    assert gpu.copula_columns_device(cols, vi, 20) is None


def test_registered_frame_matrix_is_scored_from_the_frame_store(monkeypatch):
    """A registered raw matrix is scored from the frame store's columns with the host-upload values, and a second scoring sends no column block to the device."""
    import pandas as pd

    from mlframe.feature_selection.filters import _fe_frame_device_store as store

    r = np.random.default_rng(1)
    n = 20000
    y = r.standard_normal(n)
    frame = pd.DataFrame({f"c{j}": r.standard_normal(n).astype(np.float32) for j in range(6)})
    frame["c0"] = (frame["c0"] + y).astype(np.float32)
    monkeypatch.setattr(gpu, "use_device", lambda *a, **k: True)
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "0")
    want = host._copula_mi_batch(frame.to_numpy(dtype=np.float32), y, n_bins=20)
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    first = host._copula_mi_batch(host._registered_matrix(frame), y, n_bins=20)
    sent: list = []
    real = cp.asarray

    def counting(obj, *a, **k):
        """Record the shapes of the 2-D host blocks copied to the device."""
        if isinstance(obj, np.ndarray) and obj.ndim == 2:
            sent.append(obj.shape)
        return real(obj, *a, **k)

    monkeypatch.setattr(cp, "asarray", counting)
    second = host._copula_mi_batch(host._registered_matrix(frame), y, n_bins=20)
    np.testing.assert_allclose(first, want, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(second, want, rtol=1e-12, atol=1e-12)
    assert not any(n in s for s in sent), sent
    store.clear_frame_store()


def test_stored_block_is_served_when_only_the_host_resident_verdict_picks_the_device(monkeypatch):
    """A device-resident verdict without a measurement says host while the host-resident one (upload included) picks the device: a block the store already holds is then scored from the store, not uploaded again."""
    import pandas as pd

    from mlframe.feature_selection.filters import _fe_frame_device_store as store

    r = np.random.default_rng(3)
    n = 20000
    y = r.standard_normal(n)
    frame = pd.DataFrame({f"c{j}": r.standard_normal(n).astype(np.float32) for j in range(4)})
    monkeypatch.setattr(gpu, "use_device", lambda rows, data_in_residency="host", **k: data_in_residency == "host")
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    arr = host._registered_matrix(frame)
    ranks = np.argsort(np.argsort(y, kind="stable"), kind="stable") + 1.0
    vi = np.clip(np.floor(ranks / (n + 1.0) * 20).astype(np.int64), 0, 19)
    got = host._stored_block_values(arr, np.arange(4), vi, 20)
    assert got is not None
    want = host._copula_block_values(np.ascontiguousarray(arr.T), vi, 20)
    assert np.allclose(got, want, rtol=1e-12, atol=1e-12)
    store.clear_frame_store()


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("n,k,nb", [(1500, 7, 20), (7, 6, 2), (40001, 6, 32)])
def test_the_packed_key_kernel_counts_the_tables_of_the_order_kernel(monkeypatch, n, k, nb, resident):
    """float32 columns are counted from their sorted packed keys (no unpacked order, no gathered values) into the same integer tables as the order-and-values kernel: the MI is bit-identical."""
    import mlframe.feature_selection.filters._device_sort_safe as dss

    cols, vi = _inputs(n, k, 1, np.float32)
    vi = np.minimum(vi, nb - 1)
    src = cp.asarray(cols) if resident else cols
    calls = []
    real = dss.packed_f32_sorted_keys_finite

    def counting(cp_, xd):
        """Count the packed-key sorts."""
        calls.append(xd.shape)
        return real(cp_, xd)

    monkeypatch.setattr(gpu, "packed_f32_sorted_keys_finite", counting)
    monkeypatch.setattr(cp, "isfinite", lambda *a, **k: pytest.fail("a separate finite test ran"))  # the test rides the packing pass
    got = gpu.copula_columns_device(src, vi, nb)
    assert calls, "the float32 block takes the packed-key kernel"
    monkeypatch.undo()
    monkeypatch.setattr(gpu, "packed_f32_sorted_keys_finite", lambda cp_, xd: None)
    want = gpu.copula_columns_device(src, vi, nb)
    assert got is not None and want is not None
    assert np.array_equal(got, want)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, None])
def test_the_finite_packed_keys_refuse_a_non_finite_block(bad):
    """The flagged pack returns the keys of :func:`packed_f32_sorted_keys` for a finite float32 block and ``None`` for a block holding a NaN or an infinity (or a double block)."""
    import mlframe.feature_selection.filters._device_sort_safe as dss

    cols, _vi = _inputs(3000, 6, 2, np.float32)
    if bad is not None:
        cols[4, 1234] = bad
    xd = cp.asarray(cols)
    got = dss.packed_f32_sorted_keys_finite(cp, xd)
    if bad is None:
        want = dss.packed_f32_sorted_keys(cp, xd)
        assert got is not None and got[1] == want[1] and bool(cp.array_equal(got[0], want[0]))
    else:
        assert got is None
    assert dss.packed_f32_sorted_keys_finite(cp, xd.astype(cp.float64)) is None
