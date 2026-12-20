"""A device sort under a pool with a hard limit raises cupy's OutOfMemoryError in Python instead of letting thrust abort the process."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


@pytest.fixture(autouse=True)
def _fresh_live_rooms(monkeypatch):
    """Each test starts with its own list of kept allocators (``_LIVE_ROOMS``), so a room another test left in use does not decide what a sweep here drops."""
    from mlframe.feature_selection.filters import _device_sort_safe

    monkeypatch.setattr(_device_sort_safe, "_LIVE_ROOMS", [])


def _require_device():
    """Skip without a usable device."""
    try:  # audit-exempt: except_skip_masks_call_under_test -- the guarded call is a one-element allocation that probes for a usable CUDA device; nothing under test runs in the try
        cp.zeros(1)
    except Exception:
        pytest.skip("no usable CUDA device")


def test_short_pool_raises_out_of_memory_not_abort():
    """A pool limited below the sort's temporaries raises OutOfMemoryError from the helper (a raw cupy.argsort there aborts the process)."""
    _require_device()
    from mlframe.feature_selection.filters._device_sort_safe import device_argsort, device_sort

    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        a = cp.asarray(np.random.default_rng(0).random((200, 5000)).astype(np.float32))  # 4 MB
        pool.set_limit(size=int(pool.used_bytes()) + (1 << 20))  # 1 MB of room: far less than a sort needs
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            device_argsort(a, axis=1)
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            device_sort(a, axis=1)
    pool.free_all_blocks()


def test_enough_room_sorts_like_cupy():
    """With room the helpers return what cupy.argsort / cupy.sort return."""
    _require_device()
    from mlframe.feature_selection.filters._device_sort_safe import device_argsort, device_sort

    a = cp.asarray(np.random.default_rng(1).random((50, 300)).astype(np.float32))
    assert bool(cp.all(device_argsort(a, axis=1) == cp.argsort(a, axis=1)))
    assert bool(cp.all(device_sort(a, axis=0) == cp.sort(a, axis=0)))


def test_full_device_raises_out_of_memory_even_with_pool_room(monkeypatch):
    """The device itself short (other processes or pools hold it) while the sort's own pool has no limit: the helper raises OutOfMemoryError
    (thrust aborts on a failing device allocation as on a pool limit). The device's free memory is faked: filling the real device raced the other
    workers of a parallel test run, which allocate and free on the same card."""
    _require_device()
    from mlframe.feature_selection.filters._device_sort_safe import device_argsort

    a = cp.asarray(np.random.default_rng(2).random((400, 5000)).astype(np.float64))  # 16 MB; its sort needs about 240 MB
    total = int(cp.cuda.runtime.memGetInfo()[1])
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (64 << 20, total))  # 64 MB free on the device
    pool = cp.cuda.MemoryPool()  # no limit: only the device can be short
    with cp.cuda.using_allocator(pool.malloc):
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            device_argsort(a, axis=1)


def test_sort_room_reserved_against_a_concurrent_allocation():
    """Two threads of one limited pool: one sorts while the other keeps allocating; the sort never aborts the process, it sorts or raises OutOfMemoryError."""
    import threading

    _require_device()
    from mlframe.feature_selection.filters._device_sort_safe import device_argsort

    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=96 << 20)
    outcomes = []

    def hog():
        """Allocate 2 MB blocks from the shared pool until it is full, then release them."""
        with cp.cuda.using_allocator(pool.malloc):
            held = []
            try:
                for _ in range(40):
                    held.append(cp.empty(2 << 20, dtype=cp.uint8))
            except cp.cuda.memory.OutOfMemoryError:
                pass
            del held

    def sorter():
        """Argsort a 1M-element column five times on the shared pool, recording sorted or oom."""
        with cp.cuda.using_allocator(pool.malloc):
            x = cp.random.random(1_000_000).astype(cp.float32)
            for _ in range(5):
                try:
                    outcomes.append(bool((x[device_argsort(x)][1:] >= x[device_argsort(x)][:-1]).all()))
                except cp.cuda.memory.OutOfMemoryError:
                    outcomes.append("oom")

    threads = [threading.Thread(target=hog), threading.Thread(target=sorter)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert outcomes and all(o is True or o == "oom" for o in outcomes)


_FILL_THEN_SORT = """
import cupy as cp
import numpy as np
from mlframe.feature_selection.filters._device_sort_safe import sort_room

pool = cp.cuda.MemoryPool()
pool.set_limit(size=96 << 20)
with cp.cuda.using_allocator(pool.malloc):
    rng = np.random.default_rng(0)
    x = cp.asarray(rng.random(1_000_000, dtype=np.float32))
    n_vectors = cp.asarray(rng.random((3, 200_000), dtype=np.float32))
    with sort_room(x):
        held = []
        try:
            while True:  # every byte the pool's limit still allows, taken outside this module and its lock
                held.append(pool.malloc(1 << 20))
        except cp.cuda.memory.OutOfMemoryError:
            pass
        order = cp.argsort(x)
        per_vector = [cp.argsort(n_vectors[j]) for j in range(3)]
        del held  # the checks below allocate from the pool
    ok = bool((x[order][1:] >= x[order][:-1]).all()) and all(bool((n_vectors[j][p][1:] >= n_vectors[j][p][:-1]).all()) for j, p in enumerate(per_vector))
print("SORTED" if ok else "WRONG")
"""


def test_a_pool_filled_by_another_allocation_after_the_reservation_still_sorts():
    """The pool is filled outside this module after ``sort_room`` reserved the room (as a thread of the same pool does): the sorts are served from the reserved block, freed blocks reused
    across the per-vector sorts, instead of thrust aborting the process. Run in a child process, since the failure is an abort."""
    import os
    import subprocess
    import sys

    _require_device()
    env = dict(os.environ)
    src = os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")
    env["PYTHONPATH"] = os.pathsep.join([os.path.abspath(src), env.get("PYTHONPATH", "")])
    run = subprocess.run([sys.executable, "-c", _FILL_THEN_SORT], capture_output=True, text=True, timeout=300, env=env)
    assert run.returncode == 0 and "SORTED" in run.stdout, (run.returncode, run.stdout[-2000:], run.stderr[-4000:])


def test_a_result_carved_from_the_room_outlives_the_sort():
    """A sort result carved from the reserved room stays valid after ``sort_room`` ends: the next allocation of the pool does not take its memory (the private pool
    of the room was collected under the result and gave the block back, and a later array overwrote the sorted order)."""
    import gc

    _require_device()
    from mlframe.feature_selection.filters._device_sort_safe import sort_room

    pool = cp.cuda.MemoryPool()
    pool.set_limit(size=96 << 20)
    with cp.cuda.using_allocator(pool.malloc):
        x = cp.asarray(np.random.default_rng(3).random(500_000, dtype=np.float32))
        with sort_room(x):
            held = []
            with pytest.raises(cp.cuda.memory.OutOfMemoryError):
                while True:
                    held.append(pool.malloc(1 << 20))
            order = cp.argsort(x)  # the pool is full: the order is carved from the room
        expected = cp.asnumpy(order).copy()
        del held
        gc.collect()
        filler = []
        with pytest.raises(cp.cuda.memory.OutOfMemoryError):
            while True:  # every block the pool can give back, the room's included if it was given back, overwritten
                filler.append(cp.ndarray((1 << 18,), dtype=cp.int32, memptr=pool.malloc(1 << 20)))
                filler[-1].fill(-1)
        cp.cuda.Device().synchronize()
        got = cp.asnumpy(order)
        del filler
        np.testing.assert_array_equal(got, expected)
        assert np.array_equal(np.sort(expected), np.arange(x.size)) and bool((x[order][1:] >= x[order][:-1]).all())


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_need_estimate_covers_axis0_matrix_sort(dtype):
    """The reserved room covers the measured pool high-water of an axis-0 argsort of a column matrix (float32 needed more than the old estimate gave)."""
    _require_device()
    from mlframe.feature_selection.filters._device_sort_safe import _sort_need_bytes

    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        a = cp.random.random((20000, 16)).astype(dtype)
        base = pool.total_bytes()
        idx = cp.argsort(a, axis=0)
        cp.cuda.Device().synchronize()
        peak = pool.total_bytes() - base
        need = _sort_need_bytes(a)
        del a, idx
    pool.free_all_blocks()
    assert need >= peak
