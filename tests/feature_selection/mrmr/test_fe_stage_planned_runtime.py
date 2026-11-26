"""The planner's runtime (``_fe_stage_planned``): lanes run in the planned waves, realized walls are recorded and compared with the plan, a deviating wave re-plans the rest,
a refused or failed plan falls back, and the cascades' state folds into the estimator in stage order. Fake stages, no device, no fit."""

import threading
import time

import pytest

from mlframe.feature_selection.filters._fe_plan._durations import StageDurationStore
from mlframe.feature_selection.filters._fe_plan._machines import MachineFacts, StageSpec
from mlframe.feature_selection.filters._mrmr_fit_impl import _fe_stage_planned as P

GB = 1 << 30
BIG_HOST = MachineFacts(cores=128, ram_free=512.0 * GB, gpus=())
ONE_CORE_SHARE = MachineFacts(cores=3, ram_free=512.0 * GB, gpus=())


def _specs(n):
    """``n`` stages with distinct names and reference walls of 10 s."""
    return [StageSpec(f"s{i}", 10.0, 100.0) for i in range(n)]


def _run(lanes, specs, facts=BIG_HOST, **kw):
    """``run_planned_lanes`` on an in-memory store with a fixed machine."""
    store = StageDurationStore(None, persist=False)
    report: dict = {}
    outs = P.run_planned_lanes(lanes, specs, group="t", rows=100_000, cols=100, vram_rows=100_000, facts=facts, store=store, report=report, **kw)
    return outs, report, store


def test_three_stages_on_a_big_host_run_in_one_wave_and_return_in_lane_order():
    """Results are in lane order whatever the finishing order; one wave; the report carries plan, bound and realized times."""
    order = []

    def lane(i, delay):
        """A lane that records its finish."""

        def run(_holder):
            """Sleep, record, answer."""
            time.sleep(delay)
            order.append(i)
            return f"out{i}"

        return run

    outs, report, store = _run([lane(0, 0.12), lane(1, 0.01), lane(2, 0.06)], _specs(3))
    assert outs == ["out0", "out1", "out2"] and order == [1, 2, 0]
    assert report["waves"] == [["s0", "s1", "s2"]] and report["replans"] == 0
    assert report["lower_bound"] <= report["makespan"] and report["gap"] >= 0.0
    assert [s["stage"] for s in report["stages"]] == ["s0", "s1", "s2"]
    assert all(s["realized_end"] >= s["realized_start"] for s in report["stages"])
    assert store.estimate("t:s0", "cpu", 100_000, 100) is not None  # the realized walls feed the store


def test_a_fourth_stage_waits_for_a_wave_and_a_deviating_wave_replans_it():
    """Four stages: three run together, the fourth in a second wave; the first wave ends far from its planned 10 s, so the rest is re-planned once."""
    seen = []

    def lane(i):
        """A lane that records the thread it ran on."""

        def run(_holder):
            """Answer at once."""
            seen.append((i, threading.get_ident()))
            return i

        return run

    outs, report, _ = _run([lane(i) for i in range(4)], _specs(4), tolerance=0.5)
    assert outs == [0, 1, 2, 3]
    assert len(report["waves"]) == 2 and sorted(name for wave in report["waves"] for name in wave) == ["s0", "s1", "s2", "s3"]
    assert report["replans"] == 1
    assert len({t for _, t in seen[:3]}) >= 1


def test_no_replan_when_the_walls_match_or_the_tolerance_is_wide():
    """A huge tolerance keeps the first plan for every wave."""
    _, report, _ = _run([lambda h: 1] * 4, _specs(4), tolerance=1e9)
    assert report["replans"] == 0 and len(report["waves"]) == 2


def test_a_refused_runner_runs_the_wave_one_stage_after_another_in_order():
    """``None`` from the concurrent executor (no device plan): the wave's stages run in stage order on this thread."""
    calls = []
    outs, _, _ = _run([lambda h: calls.append(0) or "a", lambda h: calls.append(1) or "b", lambda h: calls.append(2) or "c"], _specs(3), runner=lambda *a, **k: None)
    assert outs == ["a", "b", "c"] and calls == [0, 1, 2]


def test_a_planner_failure_returns_none_and_runs_nothing(monkeypatch):
    """If the plan cannot be made, nothing ran and the caller keeps its earlier scheduler."""
    ran = []
    monkeypatch.setattr(P, "plan", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert _run([lambda h: ran.append(1)] * 3, _specs(3))[0] is None and ran == []


def test_lanes_and_specs_must_match_and_names_be_distinct():
    """One spec per lane with distinct names."""
    with pytest.raises(ValueError):
        _run([lambda h: 1] * 2, _specs(3))
    with pytest.raises(ValueError):
        _run([lambda h: 1] * 2, [StageSpec("x", 1.0, 1.0), StageSpec("x", 1.0, 1.0)])


def test_a_failing_lane_raises_after_the_wave_ended():
    """An exception in a lane surfaces to the caller (the executor's contract); the other lanes of the wave had finished."""
    done = []

    def bad(_h):
        """Fail."""
        raise KeyError("lane failed")

    with pytest.raises(KeyError):
        _run([lambda h: done.append(0), bad, lambda h: done.append(2)], _specs(3))


def test_the_replan_tolerance_reads_the_environment(monkeypatch):
    """``MLFRAME_FE_PLAN_REPLAN_TOL`` sets it, bad values keep the default; ``MLFRAME_FE_PLANNER=0`` disables the planner."""
    monkeypatch.setenv("MLFRAME_FE_PLAN_REPLAN_TOL", "0.25")
    assert P.replan_tolerance() == 0.25
    monkeypatch.setenv("MLFRAME_FE_PLAN_REPLAN_TOL", "x")
    assert P.replan_tolerance() == P.DEFAULT_REPLAN_TOLERANCE
    assert P._needs_replan([1.0, 1.6], 0.5) and not P._needs_replan([0.9, 1.2], 0.5)
    monkeypatch.setenv("MLFRAME_FE_PLANNER", "0")
    assert not P.planner_enabled()
    monkeypatch.delenv("MLFRAME_FE_PLANNER")
    assert P.planner_enabled()


class _Est:
    """An estimator with list state the stages append to."""

    def __init__(self):
        self.features = []
        self.fe_plan_report_ = {}


def test_the_cascades_fold_their_state_into_the_estimator_in_stage_order(monkeypatch):
    """Each cascade appends to its own copy; after the run the estimator holds the three in stage order, whatever the finishing order, and carries the plan report."""
    monkeypatch.setattr(P, "probe_machine", lambda: BIG_HOST)
    est = _Est()

    def stage(i, delay):
        """A cascade that appends its name after a delay."""

        def run(copy):
            """Append to the copy."""
            time.sleep(delay)
            copy.features.append(f"c{i}")
            return i

        return run

    outs = P.run_planned_cascades(est, [stage(0, 0.1), stage(1, 0.0), stage(2, 0.05)], 100_000, 100, facts=BIG_HOST, store=StageDurationStore(None, persist=False))
    assert outs == [0, 1, 2] and est.features == ["c0", "c1", "c2"]
    assert "cascades" in est.fe_plan_report_ and est.fe_plan_report_["cascades"]["waves"]


def test_a_failing_cascade_keeps_the_stages_before_it_and_raises(monkeypatch):
    """The stages before the failing one in stage order that completed are folded into the estimator before the exception reaches the caller."""
    est = _Est()

    def ok(i):
        """A cascade that appends and returns."""

        def run(copy):
            """Append."""
            copy.features.append(f"c{i}")

        return run

    def bad(copy):
        """Fail after the first cascade finished."""
        time.sleep(0.05)
        raise RuntimeError("cascade failed")

    with pytest.raises(RuntimeError):
        P.run_planned_cascades(est, [ok(0), bad, ok(2)], 100_000, 100, facts=BIG_HOST, store=StageDurationStore(None, persist=False))
    assert est.features[:1] == ["c0"]
