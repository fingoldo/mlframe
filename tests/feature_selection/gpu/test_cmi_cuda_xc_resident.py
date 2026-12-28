"""XC RESIDENT MATRIX cache (2026-07-12): ``factors_data`` uploaded ONCE per fit, candidate columns
GATHERED on-device instead of re-sliced-and-re-uploaded from the host every greedy round.

Mirrors ``tests/feature_selection/filters/test_cmi_forder_view.py``'s template (the sibling cache for the SAME ``factors_data`` object in this same module):
one-copy-per-fit reuse, the weakref identity guard against a recycled id, the disabled-A/B toggle, and bit-identical dispatch output. Adds a test for the NEW
one-time whole-matrix OOB guard (``_assert_codes_in_range_2d_per_column``) that replaces the old per-round Xc-subset check.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

from mlframe.feature_selection.filters.info_theory._cmi_cuda import (
    conditional_mi_batched_dispatch,
    cupy_available,
)
from mlframe.feature_selection.filters.info_theory._entropy_kernels import conditional_mi

_HAS_GPU = cupy_available()
_gpu_only = pytest.mark.skipif(not _HAS_GPU, reason="no CUDA/cupy GPU available")


@pytest.fixture(autouse=True)
def _clear_cache():
    """Clear cache."""
    import mlframe.feature_selection.filters.info_theory._cmi_cuda as cm

    cm.clear_cmi_xc_resident_cache()
    cm.clear_cmi_resident_cache()
    yield
    cm.clear_cmi_xc_resident_cache()
    cm.clear_cmi_resident_cache()


def _matrix(n=4000, p=60, nb=12, seed=0):
    """Helper that matrix."""
    rng = np.random.default_rng(seed)
    nc = p + 2
    fd = np.empty((n, nc), dtype=np.int32, order="C")
    for c in range(nc):
        fd[:, c] = rng.integers(0, nb, n)
    fnb = np.full(nc, nb, dtype=np.int64)
    cand = np.arange(p, dtype=np.int64)
    y_index, z_index = p, p + 1
    return fd, cand, y_index, z_index, fnb


def _cpu_ref(fd, fnb, p, y_index, z_index):
    """Cpu ref."""
    return np.array([conditional_mi(fd, np.array([c]), np.array([y_index]), np.array([z_index]), None, fnb) for c in range(p)])


@_gpu_only
def test_cache_reuses_one_device_copy_per_fit():
    """Repeated dispatch calls (different candidate subsets -- successive greedy rounds) on the SAME
    factors_data object must upload the device-resident matrix exactly ONCE, not once per round."""
    import mlframe.feature_selection.filters.info_theory._cmi_cuda as cm

    fd, cand, y_index, z_index, fnb = _matrix()

    upload_calls = {"n": 0}
    import cupy as cp

    orig_asarray = cp.asarray

    def _counting_asarray(arr, *a, **kw):
        """Counting asarray."""
        if getattr(arr, "shape", None) == fd.shape:
            upload_calls["n"] += 1
        return orig_asarray(arr, *a, **kw)

    cp.asarray = _counting_asarray
    try:
        # Round 1: candidates 0..29. Round 2: candidates 30..59 (DISJOINT subset, same factors_data).
        conditional_mi_batched_dispatch(fd, cand[:30], y_index, z_index, fnb, force="cuda")
        conditional_mi_batched_dispatch(fd, cand[30:], y_index, z_index, fnb, force="cuda")
        conditional_mi_batched_dispatch(fd, cand, y_index, z_index, fnb, force="cuda")
    finally:
        cp.asarray = orig_asarray

    assert upload_calls["n"] == 1, f"factors_data-shaped cp.asarray called {upload_calls['n']} times across 3 rounds (expected 1)"
    assert len(cm._FACTORS_DEVICE_CACHE) == 1


@_gpu_only
def test_dispatch_bit_identical_resident_on_vs_off():
    """XC-resident gather ON (default) must be bit-identical to the OLD host-slice-then-upload path."""
    import mlframe.feature_selection.filters.info_theory._cmi_cuda as cm

    fd, cand, y_index, z_index, fnb = _matrix(seed=3)

    import os

    os.environ["MLFRAME_CMI_XC_RESIDENT"] = "0"
    cm.clear_cmi_xc_resident_cache()
    try:
        off = conditional_mi_batched_dispatch(fd, cand, y_index, z_index, fnb, force="cuda")
    finally:
        os.environ["MLFRAME_CMI_XC_RESIDENT"] = "1"
        cm.clear_cmi_xc_resident_cache()
    on = conditional_mi_batched_dispatch(fd, cand, y_index, z_index, fnb, force="cuda")

    assert np.array_equal(on, off), f"maxdiff={np.max(np.abs(on - off))}"
    cpu = _cpu_ref(fd, fnb, len(cand), y_index, z_index)
    # the device result keeps its own dtype: 1e-9 for double, 64 ulps of the stored type (about 7.6e-6 for float32) otherwise
    tol = 1e-9 if on.dtype == np.float64 else 64 * float(np.finfo(on.dtype).eps)
    assert np.abs(on - cpu).max() < tol, f"dtype={on.dtype} maxdiff={np.abs(on - cpu).max()}"


@_gpu_only
def test_weakref_guard_no_stale_gather_on_recycled_id():
    """A fresh factors_data must never be gathered from another array's cached device copy."""
    import mlframe.feature_selection.filters.info_theory._cmi_cuda as cm

    fd1, _cand1, _y1, _z1, fnb1 = _matrix(seed=1)
    dev1 = cm._resident_factors_device(fd1, fnb1)
    key1 = id(fd1)
    del fd1
    gc.collect()

    fd2, _cand2, _y2, _z2, fnb2 = _matrix(seed=2, nb=9)
    dev2 = cm._resident_factors_device(fd2, fnb2)
    assert np.array_equal(np.asarray(dev2.get()), fd2)
    if id(fd2) == key1:
        assert dev2 is not dev1


@_gpu_only
def test_oob_guard_fires_once_for_whole_matrix():
    """A code exceeding its OWN column's factors_nbins entry must still raise, even though the
    per-round Xc-subset check was replaced by the one-time whole-matrix guard."""
    import mlframe.feature_selection.filters.info_theory._cmi_cuda as cm

    fd, _cand, _y_index, _z_index, fnb = _matrix(seed=4, nb=5)
    fnb_bad = fnb.copy()
    fnb_bad[2] = 2  # column 2's actual codes go up to 4, but we claim only 2 bins -> OOB
    with pytest.raises(ValueError, match="out of range"):
        cm._resident_factors_device(fd, fnb_bad)


@_gpu_only
def test_disabled_ab_switch_skips_cache():
    """MLFRAME_CMI_XC_RESIDENT=0 must upload fresh every call (A/B baseline reproduction), never populating the resident cache."""
    import os

    import mlframe.feature_selection.filters.info_theory._cmi_cuda as cm

    fd, _cand, _y_index, _z_index, fnb = _matrix(seed=5)
    os.environ["MLFRAME_CMI_XC_RESIDENT"] = "0"
    try:
        cm._resident_factors_device(fd, fnb)
        assert len(cm._FACTORS_DEVICE_CACHE) == 0
    finally:
        os.environ["MLFRAME_CMI_XC_RESIDENT"] = "1"


@_gpu_only
def test_lru_bound_evicts_coldest_entry():
    """More than _FACTORS_DEVICE_MAX_ENTRIES distinct factors_data objects must evict the coldest, never grow the cache unboundedly (VRAM safety)."""
    import mlframe.feature_selection.filters.info_theory._cmi_cuda as cm

    mats = [_matrix(seed=100 + i, n=500, p=10)[0] for i in range(cm._FACTORS_DEVICE_MAX_ENTRIES + 2)]
    fnb = _matrix(seed=100, n=500, p=10)[4]
    for m in mats:
        cm._resident_factors_device(m, fnb)
    assert len(cm._FACTORS_DEVICE_CACHE) <= cm._FACTORS_DEVICE_MAX_ENTRIES


@_gpu_only
def test_candidate_blocks_equal_the_whole_launch_and_the_resident_codes_stay_narrow(monkeypatch):
    """A launch too wide for the free VRAM runs in candidate blocks: the CMI of every candidate equals the whole launch's, and the resident copy of an int8 code
    matrix stays int8 on the device (its int32 copy was 1.2 GB at 30000 x 10049), and each gathered block keeps that type (the typed gather; its rows may be padded)."""
    import mlframe.feature_selection.filters.info_theory._cmi_cuda as cm

    fd, cand, y_index, z_index, fnb = _matrix(seed=11, p=50)
    fd8 = fd.astype(np.int8)
    whole = conditional_mi_batched_dispatch(fd8, cand, y_index, z_index, fnb, force="cuda")
    dev = cm._resident_factors_device(fd8, fnb)
    assert dev.dtype == np.int8 and np.array_equal(np.asarray(dev.get()), fd8)
    widths = []
    real = cm.conditional_mi_batched_cuda

    def spy(*a, **k):
        """Record the candidates of each launch."""
        widths.append(int(k["Xc_g"].shape[0]))
        assert k["Xc_g"].dtype == np.int8 and k["Xc_g"].strides[1] == 1
        return real(*a, **k)

    monkeypatch.setattr(cm, "_should_use_cuda", lambda *a, **k: True)
    monkeypatch.setattr(cm, "_cmi_candidate_block", lambda n, p, j, *_, **_kwargs: 16)
    monkeypatch.setattr(cm, "conditional_mi_batched_cuda", spy)
    blocked = conditional_mi_batched_dispatch(fd8, cand, y_index, z_index, fnb)
    assert widths == [16, 16, 16, 2]
    assert np.array_equal(blocked, whole)


@_gpu_only
def test_no_block_that_fits_runs_the_cpu_loop_without_tripping_the_breaker(monkeypatch):
    """When not even the smallest block fits after the resident upload, the round runs the CPU loop and the GPU stays available for the next round."""
    import mlframe.feature_selection.filters.info_theory._cmi_cuda as cm

    fd, cand, y_index, z_index, fnb = _matrix(seed=12, p=20)
    monkeypatch.setattr(cm, "_should_use_cuda", lambda *a, **k: True)
    monkeypatch.setattr(cm, "_cmi_candidate_block", lambda n, p, j, *_, **_kwargs: 0)
    got = conditional_mi_batched_dispatch(fd, cand, y_index, z_index, fnb)
    assert not cm._CMI_GPU_FAILED
    np.testing.assert_allclose(got, _cpu_ref(fd, fnb, len(cand), y_index, z_index), rtol=0, atol=1e-9)


@_gpu_only
def test_candidate_block_fits_under_the_pool_limit_with_the_gather_temporary():
    """The block is sized on the room under the pool's limit, not on the device's free memory, and counts the gathered codes beside their int32 widening: a block sized on free memory
    alone was refused by a pool limited below it, and the call ran on the CPU."""
    import cupy as cp

    import mlframe.feature_selection.filters.info_theory._cmi_cuda as cm
    from mlframe.feature_selection.filters._device_budget import room_bytes, with_margin

    pool = cp.get_default_memory_pool()
    old_limit = pool.get_limit()
    n, p, joint = 100000, 4096, 64
    try:
        pool.set_limit(size=256 << 20)
        room = room_bytes(cp)
        assert room <= 256 << 20
        block = cm._cmi_candidate_block(n, p, joint, 1)
        assert block >= 1
        assert with_margin(block * (n * 5 + joint * 4)) <= room
        assert cm._cmi_candidate_block(n, p, joint, 4) <= block  # a wider resident type leaves fewer candidates per launch
    finally:
        pool.set_limit(size=old_limit)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "--tb=short"])
