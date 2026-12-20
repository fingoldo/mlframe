"""A cupy ``OutOfMemoryError`` must not trip a process-wide GPU circuit breaker; a launch fault still does.

The breakers exist for a poisoned CUDA context, where every later launch re-faults. An out-of-memory is recoverable: in a 100000 x 10000 fit two cascades ran
together on one card, the batched CMI of one ran short (a 603 MB allocation under a 2.58 GB pool limit) and the breaker sent every later CMI of the process to the
host. The order-2 floor had this rule already (``test_pair_maxt_breaker_not_tripped_by_oom.py``); these pin it on the CMI, KSG, ``mi_direct`` and order-1 sites.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _oom() -> Exception:
    """A cupy pool out-of-memory error as the allocator raises it."""
    return cp.cuda.memory.OutOfMemoryError(603 << 20, 2 << 30, 2576 << 20)


def test_is_device_oom_tells_an_out_of_memory_from_a_launch_fault():
    """The shared predicate: cupy's out-of-memory is the recoverable kind, anything else is not."""
    from mlframe.feature_selection.filters._oom_retry import is_device_oom

    assert is_device_oom(_oom())
    assert not is_device_oom(RuntimeError("cudaErrorLaunchFailure"))


@pytest.mark.parametrize("fault, tripped", [("oom", False), ("launch", True)])
def test_batched_cmi_keeps_the_card_armed_after_an_out_of_memory(monkeypatch, fault, tripped):
    """The call answers from the host either way; only a launch fault trips the CMI breaker."""
    from mlframe.feature_selection.filters.info_theory import _cmi_cuda as C

    def boom(*a, **k):
        """Stand in for the batched kernel and fail."""
        raise _oom() if fault == "oom" else RuntimeError("synthetic launch failure")

    rng = np.random.default_rng(0)
    data = rng.integers(0, 3, size=(300, 5)).astype(np.int32)
    nbins = np.full(5, 3, dtype=np.int64)
    cand = np.array([0, 1, 2], dtype=np.int64)
    expected = C._cpu_cmi_loop(data, cand, np.asarray([3]), np.asarray([4]), nbins, dtype=np.int32)
    C.reset_cmi_gpu_circuit_breaker()
    monkeypatch.setattr(C, "conditional_mi_batched_cuda", boom)
    try:
        got = C.conditional_mi_batched_dispatch(data, cand, 3, 4, nbins, force="cuda")
        np.testing.assert_allclose(got, expected)
        assert C._CMI_GPU_FAILED is tripped
    finally:
        C.reset_cmi_gpu_circuit_breaker()


@pytest.mark.parametrize("fault, tripped", [("oom", False), ("launch", True)])
def test_ksg_keeps_the_card_armed_after_an_out_of_memory(monkeypatch, fault, tripped):
    """KSG falls back to the host for the call; only a launch fault trips its breaker."""
    import mlframe.feature_selection.filters._ksg as K

    def boom(*a, **k):
        """Stand in for the device KSG and fail."""
        raise _oom() if fault == "oom" else RuntimeError("synthetic launch failure")

    K.reset_ksg_gpu_circuit_breaker()
    monkeypatch.setattr(K, "_KSG_GPU_THRESHOLD", 10)
    monkeypatch.setattr(K, "mixed_ksg_mi_gpu", boom)
    rng = np.random.default_rng(0)
    x = rng.normal(size=60)
    try:
        assert np.isfinite(K.ksg_mi_dispatch(x, x + 0.1 * rng.normal(size=60), prefer_gpu=True))
        assert K._KSG_GPU_FAILED is tripped
    finally:
        K.reset_ksg_gpu_circuit_breaker()


@pytest.mark.parametrize("fault, tripped", [("oom", False), ("launch", True)])
def test_mi_direct_keeps_the_card_armed_after_an_out_of_memory(monkeypatch, fault, tripped):
    """The GPU fastpath of ``mi_direct`` gives ``None`` (the host path runs); only a launch fault trips its breaker."""
    import mlframe.feature_selection.filters.gpu as G
    import mlframe.feature_selection.filters.permutation as P

    def boom(*a, **k):
        """Stand in for the device fastpath and fail."""
        raise _oom() if fault == "oom" else RuntimeError("synthetic launch failure")

    monkeypatch.setattr(G, "mi_direct_gpu", boom)
    monkeypatch.setattr("mlframe.feature_selection.filters._fe_gpu_vram.fe_gpu_has_vram_cushion", lambda *a, **k: True)
    monkeypatch.setattr("pyutilz.core.pythonlib.is_cuda_available", lambda: True)
    monkeypatch.setattr("mlframe.feature_selection.filters._gpu_policy.gpu_globally_disabled", lambda: False)
    P._MI_DIRECT_GPU_FAILED = False
    data = np.zeros((100, 2), dtype=np.int32)
    try:
        got = P._mi_direct_try_gpu(data, (0,), (1,), np.array([2, 2]), None, np.int32, 64, None, 0.99, None, None, 0)
        assert got is None
        assert P._MI_DIRECT_GPU_FAILED is tripped
    finally:
        P._MI_DIRECT_GPU_FAILED = False


@pytest.mark.parametrize("fault, tripped", [("oom", False), ("launch", True)])
def test_order1_floor_keeps_the_card_armed_after_an_out_of_memory(monkeypatch, fault, tripped):
    """The order-1 maxT floor gives ``None`` (the njit kernel runs); only a launch fault trips the order-1 breaker."""
    import mlframe.feature_selection.filters._permutation_null as PN
    import mlframe.feature_selection.filters._permutation_null_resident as R

    def boom(*a, **k):
        """Stand in for the device floor and fail."""
        raise _oom() if fault == "oom" else RuntimeError("synthetic launch failure")

    monkeypatch.setattr(R, "pooled_gain_floor_perms_cupy", boom)
    rng = np.random.default_rng(0)
    n, ncand, nperm = 50, 2, 4
    scaled = rng.integers(0, 4, size=ncand * n).astype(np.int32)
    offsets = np.array([0, n, 2 * n], dtype=np.int64)
    jc = np.full(ncand, 4, dtype=np.int64)
    zeros = np.zeros(ncand)
    y_perms = rng.integers(0, 2, size=(nperm, n)).astype(np.int32)
    R.reset_order1_maxt_gpu_circuit_breaker()
    try:
        assert PN._resident_floor_maxes(scaled, offsets, jc, zeros, zeros, 0.69, None, y_perms, 1.0 / n) is None
        assert R.order1_maxt_gpu_circuit_breaker_tripped() is tripped
    finally:
        R.reset_order1_maxt_gpu_circuit_breaker()
