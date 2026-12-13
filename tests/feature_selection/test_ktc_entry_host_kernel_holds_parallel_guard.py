"""The host kernel of every ``column_entry`` dispatcher runs under the process-wide parallel-kernel guard.

The dispatchers are called from thread pools (the edge pool, the enrichment stages), and the host kernels behind them are often ``prange`` kernels. Two threads inside
one ``parallel=True`` region abort the process on numba's workqueue layer (the only one macOS wheels have without OpenMP/TBB): CI shards 14, 16 and 19 lost workers to
``Numba workqueue threading layer is terminating: Concurrent access has been detected`` with two edge-pool threads stopped in ``_mi_greedy_fe_ktc._host`` at the same time.
A static scan cannot see through ``host_fn(arr, *args)`` (the kernel arrives as a parameter), so the one dispatcher holds the guard itself and these tests pin that.
"""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from mlframe import _numba_parallel_guard as _guard
from mlframe.feature_selection.filters import _ktc_entry


@pytest.fixture(autouse=True)
def _locked_guard(monkeypatch):
    """The lock only exists in the locked mode (under a thread-safe numba layer the guard is a deliberate no-op), so force it."""
    monkeypatch.setenv("MLFRAME_NUMBA_PARALLEL_GUARD", "always")
    monkeypatch.setattr(_guard, "_CONCURRENT_ENTRY_OK", None)


@pytest.fixture
def entry(monkeypatch, request):
    """``auto`` of a ``column_entry`` whose host kernel records who is inside it; the tuner registry is stubbed so nothing is registered."""
    import pyutilz.performance.kernel_tuning.registry as registry

    monkeypatch.setattr(registry, "kernel_tuner", lambda **kw: None)
    state = {"inside": 0, "max_inside": 0, "holders": [], "lock": threading.Lock()}
    state["changed"] = threading.Condition(state["lock"])

    def host(x):
        """Host stand-in: count the threads inside it and note whether the caller holds the guard."""
        with state["lock"]:
            state["inside"] += 1
            state["max_inside"] = max(state["max_inside"], state["inside"])
            state["holders"].append(_guard._entry_lock()._is_owned())
        with state["changed"]:
            state["changed"].notify_all()
            # stay inside until a second thread joins (the guard is broken: recorded above) or a second thread had time to arrive at the guard
            state["changed"].wait_for(lambda: state["inside"] >= 2, timeout=0.02)
            state["inside"] -= 1
        return np.asarray(x)

    owner = "mlframe.tests.guard_probe.guard_probe_kernel"  # ``column_entry`` installs a holder module under this name
    saved = sys.modules.get(owner)

    def _restore_owner():
        """Put back the module entry that was there before ``column_entry`` replaced it, or remove the holder when there was none."""
        if saved is None:
            sys.modules.pop(owner, None)
        else:
            sys.modules[owner] = saved

    request.addfinalizer(_restore_owner)
    _spec, auto = _ktc_entry.column_entry("mlframe.tests.guard_probe", "guard_probe_kernel", host, lambda x: None, lambda p: (), [10])
    return auto, state


def test_the_host_kernel_is_entered_while_the_caller_holds_the_guard(entry):
    """Every call reaches the host kernel with the guard lock owned by the calling thread."""
    auto, state = entry
    auto(np.arange(5.0))
    assert state["holders"] == [True]


def test_two_threads_are_never_inside_the_host_kernel_together(entry):
    """Eight pool threads calling the dispatcher at once are let into the host kernel one at a time."""
    auto, state = entry
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: auto(np.arange(5.0)), range(8)))
    assert len(state["holders"]) == 8 and all(state["holders"])
    assert state["max_inside"] == 1, "two threads were inside the host kernel at once: a prange kernel behind it would abort the process on numba's workqueue layer"
