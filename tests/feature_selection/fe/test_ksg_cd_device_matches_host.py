"""The device Ross k-NN MI gives the host kernel's value per column, with singleton classes, several class counts and ties in the labels."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _ksg_cd_fast as host
from mlframe.feature_selection.filters import _ksg_cd_gpu as gpu


def _block(n, n_classes, p, seed):
    """A scaled, noised block with class-dependent columns and one singleton class."""
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, p))
    d = r.integers(0, n_classes, n).astype(np.int64)
    d[:2] = n_classes  # a class with two members
    d[2] = n_classes + 1  # a singleton class: dropped by both kernels
    d = np.unique(d, return_inverse=True)[1].astype(np.int64)
    X[:, : p // 2] += d[:, None] * 0.4
    X = X / X.std(axis=0)
    X += 1e-10 * r.standard_normal(X.shape)
    return np.ascontiguousarray(X), d


@pytest.mark.parametrize("n,n_classes,p,k", [(2500, 2, 6, 3), (12000, 3, 9, 3), (8000, 5, 4, 5)])
def test_device_mi_equals_host(n, n_classes, p, k):
    """Per-column MI agrees to rounding."""
    X, d = _block(n, n_classes, p, 0)
    want = host._mi_cd_columns(X, d, int(d.max()) + 1, k)
    got = gpu.mi_cd_columns_device(X, d, int(d.max()) + 1, k)
    assert got is not None
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
    assert want[: p // 2].min() > want[p // 2 :].max()  # the informative columns score above the noise ones


def test_public_entry_points_route_through_the_device_when_forced(monkeypatch):
    """``ksg_mi_discrete_target_columns`` with the device chosen equals the host path chosen off."""
    X, d = _block(6000, 3, 5, 1)
    monkeypatch.setattr(gpu, "use_device", lambda n_rows: False)
    want = host.ksg_mi_discrete_target_columns(X, d, n_neighbors=3, random_state=0)
    monkeypatch.setattr(gpu, "use_device", lambda n_rows: True)
    got = host.ksg_mi_discrete_target_columns(X, d, n_neighbors=3, random_state=0)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


def test_device_mi_accepts_float32_input_without_reading_past_the_buffer():
    """A float32 block is uploaded as float64 for the double* kernel, so its MI matches the host run on the same values."""
    X, d = _block(8000, 3, 6, 1)
    X32 = X.astype(np.float32)
    want = host._mi_cd_columns(np.ascontiguousarray(X32.astype(np.float64)), d, int(d.max()) + 1, 3)
    got = gpu.mi_cd_columns_device(X32, d, int(d.max()) + 1, 3)
    assert got is not None
    assert np.allclose(got, want, rtol=1e-9, atol=1e-9), (got, want)


@pytest.fixture(autouse=True)
def _exact_double_path(monkeypatch):
    """The equality tests below compare to 1e-9, which is the float64 path; the float32 path has its own tests at the end of the file."""
    monkeypatch.setenv("MLFRAME_KSG_F32", "0")


def _tied_block(n, p, seed):
    """A noised block whose columns take few distinct values, as a discretised feature does (the 1e-10 noise is lost in float32)."""
    r = np.random.default_rng(seed)
    d = r.integers(0, 3, n).astype(np.int64)
    X = r.standard_normal((n, p))
    X[:, : p // 2] += d[:, None] * 0.4
    X = np.round(X * 8) / 8
    X = X / X.std(axis=0)
    X += 1e-10 * r.standard_normal(X.shape)
    return np.ascontiguousarray(X), d


def test_float32_path_agrees_with_host_on_tie_free_columns(monkeypatch):
    """Continuous columns run in float32 and give the host MI to the rounding of the data, with the same ordering of informative above noise."""
    monkeypatch.setenv("MLFRAME_KSG_F32", "1")
    X, d = _block(20000, 3, 8, 0)
    want = host._mi_cd_columns(X, d, int(d.max()) + 1, 3)
    got = gpu.mi_cd_columns_device(X, d, int(d.max()) + 1, 3)
    assert got is not None
    np.testing.assert_allclose(got, want, rtol=0, atol=5e-4)
    assert got[:4].min() > got[4:].max()


def test_float32_path_leaves_tied_columns_to_float64(monkeypatch):
    """Columns with equal neighbours after the float32 cast (heavy ties) are scored in float64, so they equal the host value exactly; in float32 the noise columns would score about 1.9."""
    monkeypatch.setenv("MLFRAME_KSG_F32", "1")
    X, d = _tied_block(20000, 6, 1)
    want = host._mi_cd_columns(X, d, int(d.max()) + 1, 3)
    got = gpu.mi_cd_columns_device(X, d, int(d.max()) + 1, 3)
    assert got is not None
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
    assert want[3:].max() < 0.1


def test_packed_float32_order_sorts_every_row_like_argsort():
    """The one-sort packed order of a float32 matrix (negative, positive and zero values) sorts each row exactly as a per-row argsort does."""
    r = np.random.default_rng(3)
    x = cp.asarray(r.standard_normal((7, 513)).astype(np.float32))
    x[0, :5] = 0.0
    order = gpu._packed_f32_order(cp, x)
    assert order is not None
    assert sorted(order[3].get().tolist()) == list(range(513))
    got = cp.take_along_axis(x, order, axis=1)
    np.testing.assert_array_equal(got.get(), np.sort(x.get(), axis=1))


def test_one_byte_class_labels_give_the_four_byte_values(monkeypatch):
    """The ``int8`` instance of the kernel (labels read as one byte) returns exactly the values of the ``int32`` instance, in both column types."""
    for f32 in ("0", "1"):
        monkeypatch.setenv("MLFRAME_KSG_F32", f32)
        X, d = _block(9000, 3, 8, 2)
        monkeypatch.setenv("MLFRAME_KSG_I8", "0")
        want = gpu.mi_cd_columns_device(X, d, int(d.max()) + 1, 3)
        monkeypatch.setenv("MLFRAME_KSG_I8", "1")
        got = gpu.mi_cd_columns_device(X, d, int(d.max()) + 1, 3)
        assert want is not None and got is not None
        np.testing.assert_array_equal(got, want)


def test_float32_pass_redo_columns_are_read_in_one_transfer(monkeypatch):
    """Tied columns that float32 cannot hold are rescored in double precision; the scores equal the double-precision pass and the redo sums of every block come back in one read."""
    X, d = _block(6000, 3, 8, 2)
    X[:, 1::2] = np.round(X[:, 1::2], 2)  # heavy ties: the float32 pass flags these columns for redo
    X = np.ascontiguousarray(X)
    k = int(d.max()) + 1
    monkeypatch.setenv("MLFRAME_KSG_F32", "0")
    want = gpu.mi_cd_columns_device(X, d, k, 3)
    monkeypatch.setenv("MLFRAME_KSG_F32", "1")
    calls = []
    real = cp.asnumpy
    monkeypatch.setattr(cp, "asnumpy", lambda a, *args, **kw: (calls.append(int(a.size)), real(a, *args, **kw))[1])
    got = gpu.mi_cd_columns_device(X, d, k, 3)
    assert got is not None and want is not None
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    assert len(calls) in (2, 3), calls  # the flags and float32 sums in one read, the redo sums in one read, nothing per block


@pytest.mark.parametrize("entry", ["mi_cd_columns_device", "mi_cd_columns_device_raw"])
def test_out_of_memory_in_a_block_is_retried_narrower_not_handed_to_the_host(entry, monkeypatch):
    """One out-of-memory error inside a block's kernel does not drop the device route: the block is retried at half the width and the scores equal the run without the error."""
    X, d = _block(6000, 3, 8, 4)
    k = int(d.max()) + 1
    draw = np.random.default_rng(5).standard_normal(X.shape[0])

    def run():
        """The entry under test on the same columns."""
        if entry == "mi_cd_columns_device":
            return gpu.mi_cd_columns_device(X, d, k, 3)
        return gpu.mi_cd_columns_device_raw(X, draw, d, k, 3)

    want = run()
    real = gpu._block_sums_device
    state = {"raised": 0}

    def flaky(*args, **kwargs):
        """Raise out of memory on the first call only."""
        if state["raised"] == 0:
            state["raised"] = 1
            raise cp.cuda.memory.OutOfMemoryError(1, 0)
        return real(*args, **kwargs)

    monkeypatch.setattr(gpu, "_block_sums_device", flaky)
    got = run()
    assert state["raised"] == 1
    assert want is not None and got is not None
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("i8", ["1", "0"])
@pytest.mark.parametrize("resident", [False, True])
def test_sorted_values_and_labels_come_from_the_sorted_keys_with_the_gathered_values(monkeypatch, i8, resident):
    """float32 blocks read their sorted values and labels from the sorted packed keys in one pass, and the sums equal those of the unpacked order and its two gathers (int8 and int32 labels, a dropped class)."""
    monkeypatch.setenv("MLFRAME_KSG_I8", i8)
    monkeypatch.setenv("MLFRAME_KSG_F32", "1")
    X, d = _block(6000, 3, 7, 2)
    X = X.astype(np.float32)
    X[:, 0] = np.round(X[:, 0] * 2) / 2  # tied after the cast: that column is redone in double precision
    r = np.random.default_rng(5)
    draw = r.standard_normal(X.shape[0])
    n_classes = int(d.max()) + 1
    dev = cp.asarray(np.ascontiguousarray(X.T)) if resident else None
    calls = []
    real = gpu._sorted_values_and_labels

    def counting(cp_, xd, d_dev):
        """Count the key-decoding passes."""
        got = real(cp_, xd, d_dev)
        calls.append(got is not None)
        return got

    monkeypatch.setattr(gpu, "_sorted_values_and_labels", counting)
    got = gpu.mi_cd_columns_device_raw(X, draw, d, n_classes, 3, device_cm=dev)
    assert calls and all(calls), "the float32 block takes the key-decoding pass"
    monkeypatch.setattr(gpu, "_sorted_values_and_labels", lambda cp_, xd, d_dev: None)
    want = gpu.mi_cd_columns_device_raw(X, draw, d, n_classes, 3, device_cm=dev)
    assert got is not None and want is not None
    assert np.array_equal(got, want)


def test_decoded_key_values_are_the_sorted_values():
    """The values decoded from the sorted keys are the stable ascending sort of each row, signed zeros and subnormals read as zero (the key packs them so), and each label follows its row."""
    r = np.random.default_rng(0)
    x = r.standard_normal((4, 301)).astype(np.float32)
    x[1, ::2] = -0.0
    x[1, 1::2] = 0.0
    x[2] = np.round(x[2])
    x[3, :5] = [np.inf, -np.inf, 3.0e38, -3.0e38, 1e-45]
    labels = r.integers(0, 4, 301).astype(np.int8)
    xs, ds = gpu._sorted_values_and_labels(cp, cp.asarray(x), cp.asarray(labels))
    order = np.argsort(x, axis=1, kind="stable")
    want = np.take_along_axis(x, order, axis=1)
    want = np.where(np.abs(want) < np.finfo(np.float32).tiny, np.float32(0.0), want)
    np.testing.assert_array_equal(cp.asnumpy(xs), want)
    assert not np.signbit(cp.asnumpy(xs)[1]).any()
    np.testing.assert_array_equal(cp.asnumpy(ds), labels[order])
