"""The device quantile codes (radix selection for float32, the sort variant otherwise) equal the host kernel's codes."""

import numpy as np
import pytest
from tests._cuda_require import require_cuda_device


@pytest.mark.parametrize("dtype,method", [(np.float32, "radix"), (np.float32, "sort"), (np.float64, "radix")])
@pytest.mark.parametrize("n,k", [(997, 12), (6000, 40), (20011, 9)])
def test_device_codes_equal_host(dtype, method, n, k):
    """Continuous, tied, few-level, binary, constant and heavy-tailed columns: equal codes and code counts."""
    pytest.importorskip("cupy")
    require_cuda_device()
    from mlframe.feature_selection.filters._numba_utils import quantile_codes_block
    from mlframe.feature_selection.filters._quantile_codes_gpu import quantile_codes_block_gpu

    rng = np.random.default_rng(n + k)
    v = rng.normal(size=(k, n)).astype(dtype)
    v[0] = np.round(v[0] * 2)
    v[1] = np.round(v[1] * 40)
    v[2] = 1.0
    v[3] = (rng.random(n) < 0.5).astype(dtype)
    v[4] = np.exp(v[4] * 3)
    c_h, c_d = np.empty((k, n), dtype=np.int16), np.empty((k, n), dtype=np.int16)
    nx_h, nx_d = np.empty(k, dtype=np.int64), np.empty(k, dtype=np.int64)
    quantile_codes_block(v, 10, c_h, nx_h)
    assert quantile_codes_block_gpu(v, 10, c_d, nx_d, method=method)
    np.testing.assert_array_equal(c_d, c_h)
    np.testing.assert_array_equal(nx_d, nx_h)


def test_auto_dispatch_follows_size_dtype_and_override(monkeypatch):
    """Small blocks and float64 blocks stay on the host kernel, a float32 block the swept verdict sends to the device (or the override) goes there, a device fault returns to the host."""
    from mlframe.feature_selection.filters import _quantile_codes_gpu as m

    calls = []
    monkeypatch.setattr(m, "quantile_codes_block_gpu", lambda *a, **k: calls.append("device") or True)
    def host(*a, **k):
        """Record a host-path call."""
        calls.append("host")

    small = np.zeros((6, 5000), dtype=np.float32)
    codes, nx = np.empty((6, 5000), dtype=np.int16), np.empty(6, dtype=np.int64)
    monkeypatch.delenv("MLFRAME_QUANTILE_CODES_DEVICE", raising=False)
    m.quantile_codes_block_auto(small, 10, codes, nx, host_kernel=host)
    assert calls == ["host"]
    calls.clear()
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "1")
    m.quantile_codes_block_auto(small, 10, codes, nx, host_kernel=host)
    assert calls == ["device"]
    calls.clear()
    monkeypatch.setattr(m, "quantile_codes_block_gpu", lambda *a, **k: (_ for _ in ()).throw(MemoryError("pool")))
    m.quantile_codes_block_auto(small, 10, codes, nx, host_kernel=host)
    assert calls == ["host"]
    calls.clear()
    monkeypatch.delenv("MLFRAME_QUANTILE_CODES_DEVICE")
    # the size decision is the swept verdict (its pre-sweep fallback is DEVICE_MIN_ELEMENTS, memoized per size by the tuner on the first call above), so the verdict is
    # set for "a large block" here; a float64 block stays on the host whatever the verdict
    from mlframe.feature_selection.filters import _quantile_codes_ktc

    monkeypatch.setattr(_quantile_codes_ktc, "use_device_quantile_codes", lambda elements: True)
    monkeypatch.setattr(m, "quantile_codes_block_gpu", lambda *a, **k: calls.append("device") or True)
    m.quantile_codes_block_auto(small, 10, codes, nx, host_kernel=host)
    m.quantile_codes_block_auto(small.astype(np.float64), 10, codes, nx, host_kernel=host)
    assert calls == ["device", "host"]


def test_a_genuine_oom_notes_the_shared_cooldown(monkeypatch):
    """GPU11-13 follow-up: this call site adaptively shrinks its own block (pool_column_block) rather than using fe_gpu_has_vram_cushion; a genuine cupy
    OutOfMemoryError (not the plain MemoryError the test above simulates) must arm the shared cooldown before falling back to the host kernel."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters import _quantile_codes_gpu as m
    import mlframe.feature_selection.filters._fe_gpu_vram as vram_mod

    monkeypatch.setattr(vram_mod, "_last_oom_at", {})  # this test's own cooldown table: the OOM it arms does not reach later tests
    vram_mod._reset_gpu_oom_cooldown()
    calls = []
    def host(*a, **k):
        """Record a host-path call."""
        calls.append("host")

    small = np.zeros((6, 5000), dtype=np.float32)
    codes, nx = np.empty((6, 5000), dtype=np.int16), np.empty(6, dtype=np.int64)
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "1")
    monkeypatch.setattr(m, "quantile_codes_block_gpu", lambda *a, **k: (_ for _ in ()).throw(cp.cuda.memory.OutOfMemoryError(1, 0, 0)))
    m.quantile_codes_block_auto(small, 10, codes, nx, host_kernel=host)
    assert calls == ["host"]
    assert vram_mod._in_oom_cooldown() is True
    vram_mod._reset_gpu_oom_cooldown()


def test_codes_come_back_as_bytes_when_the_bins_fit_a_byte(monkeypatch):
    """With 10 bins the code block is read back as int8 (a quarter of the int16 bytes at n=1, half here) and fills the int16 host block with the same codes."""
    cp = pytest.importorskip("cupy")
    require_cuda_device()
    from mlframe.feature_selection.filters._numba_utils import quantile_codes_block
    from mlframe.feature_selection.filters._quantile_codes_gpu import quantile_codes_block_gpu

    v = np.random.default_rng(5).normal(size=(6, 4000)).astype(np.float32)
    c_h, c_d = np.empty((6, 4000), dtype=np.int16), np.empty((6, 4000), dtype=np.int16)
    nx_h, nx_d = np.empty(6, dtype=np.int64), np.empty(6, dtype=np.int64)
    quantile_codes_block(v, 10, c_h, nx_h)
    seen = []
    real = cp.asnumpy
    monkeypatch.setattr(cp, "asnumpy", lambda a, *x, **kw: (seen.append((int(a.size), str(a.dtype))), real(a, *x, **kw))[1])
    assert quantile_codes_block_gpu(v, 10, c_d, nx_d)
    assert max(seen)[1] == "int8"  # the (columns, rows) code block is the largest read
    np.testing.assert_array_equal(c_d, c_h)


def test_resident_block_codes_come_back_as_bytes_when_the_bins_fit_a_byte(monkeypatch):
    """The resident float32 block is read back as int8 with 10 bins and the host codes equal the host kernel's; 200 bins keep the int16 read."""
    cp = pytest.importorskip("cupy")
    require_cuda_device()
    from mlframe.feature_selection.filters._numba_utils import quantile_codes_block
    from mlframe.feature_selection.filters._quantile_codes_gpu import quantile_codes_resident_f32

    v = np.random.default_rng(6).normal(size=(6, 4000)).astype(np.float32)
    v_dev = cp.asarray(v)
    for bins, dtype in ((10, "int8"), (200, "int16")):
        c_h, c_d = np.empty((6, 4000), dtype=np.int16), np.empty((6, 4000), dtype=np.int16)
        nx_h, nx_d = np.empty(6, dtype=np.int64), np.empty(6, dtype=np.int64)
        quantile_codes_block(v, bins, c_h, nx_h)
        seen = []
        real = cp.asnumpy

        def spy(a, *x, _seen=seen, _real=real, **kw):
            """Record the size and dtype of every device-to-host read, then read."""
            _seen.append((int(a.size), str(a.dtype)))
            return _real(a, *x, **kw)

        monkeypatch.setattr(cp, "asnumpy", spy)
        quantile_codes_resident_f32(cp, v_dev, bins, c_d, nx_d)
        monkeypatch.setattr(cp, "asnumpy", real)
        assert max(seen)[1] == dtype
        np.testing.assert_array_equal(c_d, c_h)
        np.testing.assert_array_equal(nx_d, nx_h)


def test_the_swept_verdict_decides_below_the_pre_sweep_crossover(monkeypatch):
    """Outside the strict-resident path no fixed floor sits in front of the cache: a block far below ``DEVICE_MIN_ELEMENTS`` goes to the device when the verdict says so."""
    from mlframe.feature_selection.filters import _quantile_codes_gpu as m
    from mlframe.feature_selection.filters import _quantile_codes_ktc as ktc

    monkeypatch.delenv("MLFRAME_QUANTILE_CODES_DEVICE", raising=False)
    monkeypatch.setattr(m, "_device_min_elements", lambda: 0)
    monkeypatch.setattr(ktc, "use_device_quantile_codes", lambda _elements: True)
    assert m._device_wanted(np.float32, 10_000) is True
    monkeypatch.setattr(ktc, "use_device_quantile_codes", lambda _elements: False)
    assert m._device_wanted(np.float32, 10_000_000) is False
