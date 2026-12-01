"""The execution log: every timed interval is a record with its start and end, thread, nesting, memory readings, the annotations and kernel-tuning decisions made inside it; a fit stores its own slice."""

from __future__ import annotations

import threading

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _fe_execution_log as X
from mlframe.feature_selection.filters import _fe_family_timing as T


def test_intervals_become_records_with_nesting_and_annotations():
    """A nested pair of timers gives two records in start order, the inner one with the outer as parent, and annotations land on the innermost open interval."""
    X.reset()
    mark = X.mark()
    with T.fe_family_timer("outer", in_gb=0.5):
        X.annotate(rows=1000, cols=7)
        with T.fe_family_timer("inner"):
            X.annotate(path="device_v4")
            X.count(blocks=1)
            X.count(blocks=2)
            X.note_ktc("some_kernel", 12345, True)
    events = X.since(mark)
    assert [e["name"] for e in events] == ["outer", "inner"]
    outer, inner = events
    assert inner["parent"] == "outer" and inner["depth"] == 1 and outer["depth"] == 0 and outer["parent"] is None
    assert outer["info"] == {"rows": 1000, "cols": 7} and inner["info"] == {"path": "device_v4", "blocks": 3}
    assert inner["ktc"] == [{"label": "some_kernel", "work": 12345, "device": True}] and outer["ktc"] == []
    assert outer["t_start"] <= inner["t_start"] <= inner["t_end"] <= outer["t_end"] and outer["wall_s"] >= inner["wall_s"] >= 0.0
    assert outer["in_gb"] == 0.5 and outer["thread"] == threading.get_ident()
    assert "rss_mb_start" in outer and "rss_mb_end" in outer and outer["inflight"] == 0 and inner["inflight"] == 1


def test_a_gate_lap_and_a_direct_record_are_records():
    """The gate laps of the FE families and a directly recorded wall appear in the log with their names."""
    X.reset()
    mark = X.mark()
    lap = T.FamilyLapTimer()
    lap.gate("some_flag", True)
    lap.close()
    T.record_fe_family_wall("measured_by_caller", 0.25)
    names = [e["name"] for e in X.since(mark)]
    assert names == ["gate:some_flag", "measured_by_caller"]
    assert X.since(mark)[1]["wall_s"] == 0.25


def test_threads_keep_their_own_nesting():
    """Intervals opened on two threads at once do not become each other's parents, and each carries its thread."""
    X.reset()
    mark = X.mark()
    barrier = threading.Barrier(2)

    def work(label: str) -> None:
        """One timed interval, started together with the other thread's."""
        with T.fe_family_timer(label):
            barrier.wait(timeout=10)
            X.annotate(label=label)

    threads = [threading.Thread(target=work, args=(f"t{i}",), name=f"worker{i}") for i in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    events = {e["name"]: e for e in X.since(mark)}
    assert set(events) == {"t0", "t1"} and all(e["parent"] is None and e["depth"] == 0 for e in events.values())
    assert events["t0"]["thread"] != events["t1"]["thread"] and {e["thread_name"] for e in events.values()} == {"worker0", "worker1"}
    assert max(e["inflight"] for e in events.values()) == 1


def test_the_log_can_be_switched_off(monkeypatch):
    """``MLFRAME_EXEC_LOG=0``: no record, and the timers still work."""
    monkeypatch.setenv(X.ENV, "0")
    X.reset()
    with T.fe_family_timer("quiet"):
        X.annotate(a=1)
    assert X.since(0) == []


def test_frame_flattens_info_and_counts_ktc_decisions():
    """The frame has one row per record, ``info.<key>`` columns and the number of kernel-tuning decisions."""
    X.reset()
    mark = X.mark()
    with T.fe_family_timer("stage_a"):
        X.annotate(rows=5)
        X.note_ktc("k", 1, False)
        X.note_ktc("k2", 2, True)
    frame = X.frame(X.since(mark))
    assert isinstance(frame, pd.DataFrame) and list(frame["name"]) == ["stage_a"]
    assert int(frame["n_ktc"].iloc[0]) == 2 and int(frame["info.rows"].iloc[0]) == 5 and np.isfinite(frame["wall_s"]).all()


def test_a_fit_stores_its_own_slice(monkeypatch):
    """A small fit leaves ``fe_execution_log_`` with the stages of that fit only, and ``get_fe_execution_log()`` returns it as a frame with the stage tree."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    rng = np.random.default_rng(0)
    X_df = pd.DataFrame(rng.standard_normal((3000, 5)), columns=list("abcde"))
    y = (X_df["a"] * X_df["b"] + 0.3 * rng.standard_normal(3000) > 0).astype(int)
    X.reset()
    with T.fe_family_timer("before_the_fit"):
        pass
    model = MRMR(verbose=0, random_seed=0, n_jobs=1, fe_max_steps=1, fit_cache_max=0).fit(X_df, y)
    names = {e["name"] for e in model.fe_execution_log_}
    assert model.fe_execution_log_ and "before_the_fit" not in names
    log = model.get_fe_execution_log()
    assert len(log) == len(model.fe_execution_log_) and {"name", "parent", "wall_s", "t_start", "t_end", "thread_name"} <= set(log.columns)
    assert (log["t_end"] >= log["t_start"]).all() and log["seq"].is_monotonic_increasing
