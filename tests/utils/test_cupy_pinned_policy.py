"""Uploads under the pinned policy: above-cap and failed pinned allocations take cupy's synchronous copy and the data arrive intact."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _device_ok():
    """Device ok."""
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _device_ok(), reason="no CUDA device")


def test_uploads_intact_below_and_above_cap():
    """Uploads intact below and above cap."""
    from mlframe.utils.cupy_pinned import install_pinned_policy

    install_pinned_policy()
    rng = np.random.default_rng(0)
    for n in (1000, (64 << 20) // 8):
        a = rng.standard_normal(n)
        np.testing.assert_array_equal(cp.asnumpy(cp.asarray(a)), a)


def test_failed_pinned_alloc_falls_back(monkeypatch):
    """Failed pinned alloc falls back."""
    from cupy_backends.cuda.api import runtime

    import mlframe.utils.cupy_pinned as mod

    class _Boom:
        """Boom."""

        def malloc(self, nbytes):
            """Malloc."""
            raise runtime.CUDARuntimeError(208)  # cudaErrorAlreadyMapped, as the Windows driver reports a failed cudaHostAlloc

    monkeypatch.setattr(mod, "_installed", False)
    monkeypatch.setattr(mod, "_PINNED_POOL", [])  # the pool is made once per process: a fresh slot so the failing pool is the one the policy draws from
    monkeypatch.setattr(mod, "_make_pool", lambda _pm: _Boom())
    monkeypatch.setenv("MLFRAME_PINNED_STAGING_MAX_MB", "64")
    mod.install_pinned_policy()
    a = np.arange(1000, dtype=np.float64)
    np.testing.assert_array_equal(cp.asnumpy(cp.asarray(a)), a)


def test_install_retries_after_failed_import_and_sets_flag_only_on_success(monkeypatch):
    """A first call whose cupy import fails leaves the flag unset; the next call performs the install."""
    import sys
    import types

    import mlframe.utils.cupy_pinned as mod

    calls = []
    fake_cp = types.ModuleType("cupy")
    fake_cuda = types.ModuleType("cupy.cuda")
    fake_cuda.pinned_memory = types.ModuleType("cupy.cuda.pinned_memory")
    fake_cuda.set_pinned_memory_allocator = lambda alloc: calls.append(alloc)
    fake_cp.cuda = fake_cuda
    fake_api = types.ModuleType("cupy_backends.cuda.api")
    fake_api.runtime = types.ModuleType("cupy_backends.cuda.api.runtime")
    monkeypatch.setattr(mod, "_installed", False)
    monkeypatch.setattr(mod, "_make_pool", lambda _pm: object())
    monkeypatch.setitem(sys.modules, "cupy", None)
    mod.install_pinned_policy()
    assert mod._installed is False
    for name, m in (("cupy", fake_cp), ("cupy.cuda", fake_cuda), ("cupy.cuda.pinned_memory", fake_cuda.pinned_memory),
                    ("cupy_backends", types.ModuleType("cupy_backends")), ("cupy_backends.cuda", types.ModuleType("cupy_backends.cuda")),
                    ("cupy_backends.cuda.api", fake_api), ("cupy_backends.cuda.api.runtime", fake_api.runtime)):
        monkeypatch.setitem(sys.modules, name, m)
    mod.install_pinned_policy()
    assert len(calls) == 1
    assert mod._installed is True


def test_explicit_pinned_buffers_are_page_locked_under_the_policy(monkeypatch):
    """With the policy installed at its default cap of 0, ``cupyx.empty_pinned`` is refused (the capped allocator), while ``empty_pinned`` / ``alloc_pinned`` give page-locked
    memory from the policy's pool, and a device array downloads into it intact."""
    import cupyx
    from cupy_backends.cuda.api import runtime

    import mlframe.utils.cupy_pinned as mod

    monkeypatch.delenv("MLFRAME_PINNED_STAGING_MAX_MB", raising=False)
    monkeypatch.setattr(mod, "_installed", False)
    mod.install_pinned_policy()
    with pytest.raises(runtime.CUDARuntimeError):
        cupyx.empty_pinned((1000,), np.float32)
    out = mod.empty_pinned((300, 7), np.float32)
    assert out.shape == (300, 7) and out.dtype == np.float32
    attrs = runtime.pointerGetAttributes(out.ctypes.data)
    assert attrs.type == runtime.memoryTypeHost  # page-locked host memory, registered with the driver
    src = cp.arange(2100, dtype=cp.float32).reshape(300, 7)
    src.get(out=out)
    np.testing.assert_array_equal(out, cp.asnumpy(src))
    raw = mod.alloc_pinned(4096)
    assert runtime.pointerGetAttributes(raw.ptr).type == runtime.memoryTypeHost


def test_mdlp_presort_runs_on_the_device_under_the_policy(monkeypatch):
    """The MDLP device presort stages its columns in page-locked memory: with the policy installed it used to fail every block and leave it to the host."""
    import mlframe.utils.cupy_pinned as mod
    from mlframe.feature_selection.filters import _mdlp_gpu_presort as presort

    monkeypatch.delenv("MLFRAME_PINNED_STAGING_MAX_MB", raising=False)
    monkeypatch.setattr(mod, "_installed", False)
    mod.install_pinned_policy()
    rng = np.random.default_rng(0)
    n = 9000
    labels = rng.integers(0, 3, n).astype(np.int64)
    cols = [rng.standard_normal(n).astype(np.float32) for _ in range(3)]
    got = presort.presort_block(cols, labels)
    assert len(got) == 3 and all(g is not None for g in got)
    order = np.argsort(cols[0], kind="stable")
    np.testing.assert_array_equal(got[0].xs, cols[0][order].astype(np.float64))
