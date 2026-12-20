"""The worker threads of a stage share the replay scope of the thread that started them: what they replay on the same rows is replayed (and read back from the device) once.

The replay scope is thread-local. The two dry credit runs of the target-link choice ran on two threads outside it, each cut the frame to the same rows on its own and replayed
the same engineered controls, so the strict fit copied the same column back from the device twice (``test_strict_fit_does_not_copy_the_same_content_back_repeatedly``).
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._target_transform_record import _both_forms_mae
from mlframe.feature_selection.filters.engineered_recipes import current_replay_scope, joined_replay_scope, scope_memo, scoped_row_frame
from mlframe.feature_selection.filters.engineered_recipes.shared import replay_value_cache


def test_threads_joined_to_one_scope_make_a_memo_value_once():
    """Two threads asking for one key at once: the value is made once and both get the same object; outside a scope every call makes it."""
    calls = []
    barrier = threading.Barrier(2)
    asked = threading.Condition()
    askers = [0]

    def make():
        """A value, counted; it is made only once both workers have asked for the key, so the second one asks while the first is still making it."""
        calls.append(threading.current_thread().name)
        with asked:
            asked.wait_for(lambda: askers[0] >= 2, timeout=10.0)
        return object()

    with replay_value_cache():
        scope = current_replay_scope()

        def work():
            """Ask for the key on a worker joined to the caller's scope."""
            with joined_replay_scope(scope):
                barrier.wait()
                with asked:
                    askers[0] += 1
                    asked.notify_all()
                return scope_memo(("controls", 1), make)

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.submit(work), pool.submit(work)
            assert first.result() is second.result()
    assert len(calls) == 1
    assert scope_memo(("controls", 1), make) is not scope_memo(("controls", 1), make)  # no scope: no memo
    assert len(calls) == 3


def test_threads_joined_to_one_scope_get_one_row_frame():
    """The row frame of the same rows is one object on both threads, so their replays share the scope's memo key (the frame)."""
    X = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0) * 2})
    rows = np.arange(0, 100, 3)
    barrier = threading.Barrier(2)
    with replay_value_cache():
        scope = current_replay_scope()

        def work():
            """Cut the frame on a worker joined to the caller's scope."""
            with joined_replay_scope(scope):
                barrier.wait()
                return scoped_row_frame(X, rows)

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.submit(work), pool.submit(work)
            assert first.result() is second.result()


def test_both_dry_runs_see_the_callers_replay_scope(monkeypatch):
    """The two dry runs of the target-link choice run on two threads in the caller's replay scope; the caller's own scope is unchanged afterwards."""
    monkeypatch.setenv("MLFRAME_CREDIT_THREADS", "2")
    seen = {}
    barrier = threading.Barrier(2, timeout=30)

    def run(name):
        """Record the scope and thread of a dry run."""

        def _run():
            """The dry run's stand-in: both runs meet at the barrier, so they run at once on two threads."""
            barrier.wait()
            seen[name] = (current_replay_scope(), threading.current_thread().name)
            return 1.0

        return _run

    with replay_value_cache():
        scope = current_replay_scope()
        assert _both_forms_mae(run("plain"), run("linked")) == (1.0, 1.0)
        assert current_replay_scope() is scope
    assert seen["plain"][0] is scope and seen["linked"][0] is scope
    assert seen["plain"][1] != seen["linked"][1], "the dry runs were expected on two threads"
