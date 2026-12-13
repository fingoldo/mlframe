"""The device scan of the out-of-fold warp family scores the columns as the host pool does and leaves the emitted column to the host service."""

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")


def _cuda_usable() -> bool:
    """Whether a CUDA device is visible: with ``device=True`` the scan then runs on it, and a fallback to the host pool is a failure."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_usable(), reason="no usable CUDA device")

from mlframe.feature_selection.filters import _oof_warp_fe as warp
from mlframe.feature_selection.filters._fe_frame_ops import fe_stack_rows

_STATS = ("mi_raw", "mi_warp", "gain", "se", "bulk_gain", "bulk_se")


def _frame(n: int = 8000, classes: int = 2) -> "tuple[pd.DataFrame, np.ndarray]":
    """Eight float32 columns: a sine and a bump effect on the target, noise, one column with missing and infinite values, one nominal-like, one constant, one with heavy tails."""
    rng = np.random.default_rng(3)
    xs = rng.standard_normal((n, 8)).astype(np.float32)
    score = np.sin(4.0 * xs[:, 0]) + (np.abs(xs[:, 1]) < 0.4) * 1.5 + 0.3 * rng.standard_normal(n)
    xs[rng.random(n) < 0.03, 3] = np.nan
    xs[:5, 3] = np.inf
    xs[:, 4] = rng.integers(0, 3, n)
    xs[:, 5] = 1.0
    xs[:, 6] = rng.standard_cauchy(n).astype(np.float32)
    y = np.digitize(score, np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1])).astype(np.int64)
    return pd.DataFrame(xs, columns=[f"c{j}" for j in range(8)]), y


def _scan_both(X: pd.DataFrame, y: np.ndarray, **kw) -> "tuple[list, list]":
    """The host pool's and the device scan's candidates; the forced device scan must have run on the device."""
    host = warp.warp_candidates(X, y, list(X.columns), device=False, **kw)
    dev = warp.warp_candidates(X, y, list(X.columns), device=True, **kw)
    assert dev and all(c["scored_on"] == "device" for c in dev), "the forced device warp scan fell back to the host pool"
    assert host and all(c["scored_on"] == "host" for c in host)
    return host, dev


def _assert_same(host: list, dev: list) -> None:
    """Same candidates in the same order with the same statistics."""
    assert [(c["col"], c["cls"]) for c in host] == [(c["col"], c["cls"]) for c in dev]
    for k in _STATS:
        np.testing.assert_allclose([c[k] for c in dev], [c[k] for c in host], rtol=1e-6, atol=1e-9, err_msg=k)


def test_device_scan_matches_the_host_pool():
    """Every usable column gets the host's statistics; the nominal-like and the constant column are skipped by both."""
    X, y = _frame()
    host, dev = _scan_both(X, y)
    _assert_same(host, dev)
    assert {c["col"] for c in dev} == {"c0", "c1", "c2", "c3", "c6", "c7"}
    assert all(c["fit"] is None for c in dev)


def test_device_scan_matches_on_a_row_sample_and_with_one_vs_rest_targets():
    """The scan rows are a sample of the frame and each class has its own warp target."""
    X, y = _frame(9000, classes=3)
    host, dev = _scan_both(X, y, scan_rows=4001, multiclass="ovr")
    assert len({c["cls"] for c in dev}) == 3
    _assert_same(host, dev)


def test_device_scored_candidate_is_fitted_by_the_host_service():
    """The fit made on request and the training column of a device-scored candidate are the host scan's, to the bit."""
    X, y = _frame()
    host, dev = _scan_both(X, y)
    for h, d in zip(host, dev):
        fit = warp.candidate_fit(d)
        for k in ("oof", "cx", "cy"):
            np.testing.assert_array_equal(fit[k], h["fit"][k])
        assert fit["fill"] == h["fit"]["fill"]
        np.testing.assert_array_equal(warp.training_column(d), warp.training_column(h))


def test_family_emits_the_same_columns_through_the_device_scan(monkeypatch):
    """``hybrid_oof_warp_fe`` appends the same warp columns, values and recipes whichever side scanned."""
    X, y = _frame()
    _scan_both(X, y)
    out = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("MLFRAME_OOF_WARP_DEVICE", flag)
        _x_aug, appended, recipes, enc = warp.hybrid_oof_warp_fe(X, y)
        out[flag] = (appended, enc, recipes)
    assert out["0"][0] == out["1"][0] and out["1"][0]
    pd.testing.assert_frame_equal(out["0"][1], out["1"][1])
    for a, b in zip(out["0"][2], out["1"][2]):
        np.testing.assert_array_equal(a.extra["cy"], b.extra["cy"])


def test_stack_rows_is_the_stack_of_the_columns():
    """Row ``j`` is column ``j`` cast to the dtype, for strided columns longer than a tile."""
    base = np.random.default_rng(0).standard_normal((2500, 5))
    got = fe_stack_rows([base[:, j] for j in range(5)], np.float32)
    assert got.flags.c_contiguous and got.dtype == np.float32
    np.testing.assert_array_equal(got, base.T.astype(np.float32))


def test_row_quantiles_are_numpys_to_the_bit():
    """The device edges equal ``np.quantile`` of each row's sample exactly, also where the position of a quantile is a whole number (29406 values: an edge that is a sample itself decides
    the bin of that sample, and a position off by one rounding moved a row to the next bin and the warp table with it)."""
    from mlframe.feature_selection.filters._oof_warp_gpu import _row_quantiles

    rng = np.random.default_rng(1)
    counts = np.array([29406, 29405, 401, 21, 30000], dtype=np.int64)
    rows = np.full((len(counts), 30000), np.inf, dtype=np.float32)
    for r, c in enumerate(counts):
        rows[r, :c] = np.sort(rng.standard_normal(c).astype(np.float32))
    for probs in (np.linspace(0.0, 1.0, 21)[1:-1], np.linspace(0.0, 1.0, 11)[1:-1], np.array([0.025, 0.975])):
        got = cp.asnumpy(_row_quantiles(cp, cp.asarray(rows), cp.asarray(counts), probs))
        want = np.stack([np.quantile(rows[r, :c], probs) for r, c in enumerate(counts)])
        np.testing.assert_array_equal(got, want)


def test_device_scan_through_the_frame_store_equals_the_upload_and_sends_less(monkeypatch):
    """With the frame store on the scan reads the frame's stored device columns: the same statistics, and a second scan of the frame uploads no column again."""
    from mlframe.feature_selection.filters import _fe_frame_device_store as store

    X, y = _frame()
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "0")
    _host, plain = _scan_both(X, y)
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    stored = warp.warp_candidates(X, y, list(X.columns), device=True)
    assert stored and all(c["scored_on"] == "device" for c in stored)
    _assert_same(plain, stored)
    sent = [0]
    real = cp.asarray

    def counting(obj, *a, **k):
        """Count the host bytes copied to the device."""
        if isinstance(obj, np.ndarray) and obj.ndim == 2:
            sent[0] += obj.nbytes
        return real(obj, *a, **k)

    monkeypatch.setattr(cp, "asarray", counting)
    again = warp.warp_candidates(X, y, list(X.columns), device=True)
    _assert_same(plain, again)
    assert sent[0] == 0, "the frame's columns were uploaded again"
    store.clear_frame_store()


def test_pointwise_table_kernel_equals_the_elementwise_chain():
    """The one-kernel pointwise MI table equals the where/log/divide chain it replaced, bit for bit, with a mask and empty cells."""
    import cupy as cp
    import numpy as np

    from mlframe.feature_selection.filters import _oof_warp_gpu as W

    rng = np.random.default_rng(0)
    codes = cp.asarray(rng.integers(0, 6, (5, 4000)).astype(np.int32))
    y = cp.asarray(rng.integers(0, 3, 4000).astype(np.int32))
    mask = cp.asarray(rng.random(4000) > 0.3)
    n_cols, n_codes, ky = 5, 6, 3
    dump = n_cols * n_codes * ky
    key = (cp.arange(n_cols, dtype=cp.int32)[:, None] * n_codes + codes) * ky + y[None, :]
    key = cp.where(mask, key, dump)
    joint = cp.bincount(key.ravel(), minlength=dump + 1)[:dump].reshape(n_cols, n_codes, ky).astype(cp.float64)
    px, py = joint.sum(axis=2, keepdims=True), joint.sum(axis=1, keepdims=True)
    n = joint.sum(axis=(1, 2), keepdims=True)
    den = px * py
    table = cp.where(joint > 0, cp.log(cp.where(joint > 0, joint * n, 1.0) / cp.where(den > 0, den, 1.0)), 0.0)
    want = cp.concatenate([table.ravel(), cp.zeros(1, dtype=cp.float64)])[key]
    assert bool((W._pointwise(cp, codes, y, n_codes, ky, mask) == want).all())


def test_float32_frame_columns_reach_the_scan_without_a_stacked_copy(monkeypatch):
    """A frame whose columns hold the scan's dtype hands its column views to the device scan (no stacked copy), with the statistics a stacked copy gives."""
    from mlframe.feature_selection.filters import _fe_frame_ops as ops

    X, y = _frame()
    stacked: list = []
    real_stack = ops.fe_stack_rows

    def spy(columns, dtype):
        """The real stack, remembering that it ran."""
        stacked.append(len(columns))
        return real_stack(columns, dtype)

    monkeypatch.setattr(ops, "fe_stack_rows", spy)
    views = warp.warp_candidates(X, y, list(X.columns), device=True)
    assert views and all(c["scored_on"] == "device" for c in views), "the forced device warp scan fell back to the host pool"
    assert stacked == []
    real_values = ops.fe_column_values
    monkeypatch.setattr(
        ops, "fe_column_values", lambda F, c: real_values(F, c).astype(np.float64)
    )  # float64 views: the scan dtype differs, so they are stacked (an exact round trip)
    copies = warp.warp_candidates(X, y, list(X.columns), device=True)
    assert stacked
    assert [(c["col"], c["cls"]) for c in views] == [(c["col"], c["cls"]) for c in copies]
    assert views and _STATS
    for a, b in zip(views, copies):
        for k in _STATS:
            assert a[k] == b[k], k


def test_device_scan_repeats_bit_for_bit_without_host_synced_counts(monkeypatch):
    """Two identical device scans give the same bits, and no pass goes through ``cupy.bincount`` (which reads the key max on the host every call).

    The fold-table sums used to be double atomics, whose last bits changed from call to call; the warp edges moved with them and the gain jittered near 1e-5."""
    X, y = _frame(20000)
    calls = []
    real = cp.bincount
    monkeypatch.setattr(cp, "bincount", lambda *a, **k: calls.append(1) or real(*a, **k))
    first = warp.warp_candidates(X, y, list(X.columns), device=True)
    assert first and all(c["scored_on"] == "device" for c in first), "the forced device warp scan fell back to the host pool"
    second = warp.warp_candidates(X, y, list(X.columns), device=True)
    assert not calls
    assert _STATS
    for k in _STATS:
        assert [c[k] for c in first] == [c[k] for c in second], k


def test_device_blocks_fill_the_room_they_are_given(monkeypatch):
    """Under a fixed room the scan's column blocks peak inside it and use a fair share of it.

    The block figure was 96 bytes x (targets // 2 + 1) x slack 3 per element against a measured peak of 61: inside the fit 1000 columns went through about 63 blocks per call, a stream
    of small launches that kept the card near 44% for the whole stage."""
    from cupy.cuda import memory_hook

    from mlframe.feature_selection.filters import _device_sort_safe, _oof_warp_gpu

    class Peak(memory_hook.MemoryHook):
        """Peak device bytes the default pool hands out while active, above what it held at the start.

        Read from the pool at every allocation, not summed per allocation: a sort's allocations are carved from the room ``sort_room`` reserved in the pool (the first
        piece at the room's own address), so a per-pointer sum counted the room and its pieces both and never took the room off again."""

        name = "peak"

        def __init__(self):
            """No bytes held yet above the pool's current use."""
            self.pool = cp.get_default_memory_pool()
            self.base = int(self.pool.used_bytes())
            self.peak = 0

        def malloc_postprocess(self, device_id, size, mem_size, mem_ptr, pmem_id):
            """Raise the peak to the pool's bytes in use."""
            self.peak = max(self.peak, int(self.pool.used_bytes()) - self.base)

    rng = np.random.default_rng(5)
    n, k = 20000, 96
    X = pd.DataFrame(rng.standard_normal((n, k)).astype(np.float32), columns=[f"c{j}" for j in range(k)])
    y = (np.sin(3.0 * X["c0"].to_numpy()) + 0.3 * rng.standard_normal(n) > 0).astype(np.int64)
    room = 24 * n * 100
    monkeypatch.setattr(_device_sort_safe, "device_room", lambda cp_: room)
    widths = []
    real = _oof_warp_gpu._block_stats

    def spy(cp_, xr, *a, **kw):
        """Record the block width, then score the block."""
        widths.append(int(xr.shape[0]))
        return real(cp_, xr, *a, **kw)

    monkeypatch.setattr(_oof_warp_gpu, "_block_stats", spy)
    warp.warp_candidates(X, y, list(X.columns), device=True)  # warm: kernels compiled, caches filled
    assert widths, "the forced device warp scan scored no block on the device"
    widths.clear()
    cp.get_default_memory_pool().free_all_blocks()
    hook = Peak()
    with hook:
        warp.warp_candidates(X, y, list(X.columns), device=True)
    assert widths and max(widths) < k
    assert hook.peak <= room
    assert hook.peak >= room // 4, (hook.peak, room, widths)
