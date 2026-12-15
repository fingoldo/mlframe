"""The planner's runtime (``_fe_stage_planned``): lanes run through the dispatcher in the planned order without a barrier between the plan's waves, realized walls are recorded and compared with the plan,
a refused or failed plan falls back, and the cascades' state folds into the estimator in stage order. Fake stages, no device, no fit."""

import threading

import pytest

from mlframe.feature_selection.filters._fe_plan._durations import StageDurationStore
from mlframe.feature_selection.filters._fe_plan._machines import GpuFacts, MachineFacts, StageSpec
from mlframe.feature_selection.filters._mrmr_fit_impl import _fe_stage_planned as P
from mlframe.feature_selection.filters._mrmr_fit_impl._fe_stage_dispatch import concurrent_scale

GB = 1 << 30
BIG_HOST = MachineFacts(cores=128, ram_free=512.0 * GB, gpus=())
ONE_CORE_SHARE = MachineFacts(cores=3, ram_free=512.0 * GB, gpus=())


def _specs(n):
    """``n`` stages with distinct names and reference walls of 10 s."""
    return [StageSpec(f"s{i}", 10.0, 100.0) for i in range(n)]


def _watch_blocking(dispatcher):
    """An event that is set once some thread waits in ``dispatcher.enter`` for room: the dispatcher's condition reports its first wait."""
    blocked = threading.Event()

    class _Watched(type(dispatcher._cond)):  # type: ignore[misc]
        """A condition that says when a thread starts to wait on it."""

        def wait(self, timeout=None):
            """Report the wait, then wait."""
            blocked.set()
            return super().wait(timeout)

    dispatcher._cond = _Watched()
    return blocked


def _run(lanes, specs, facts=BIG_HOST, **kw):
    """``run_planned_lanes`` on an in-memory store with a fixed machine."""
    store = StageDurationStore(None, persist=False)
    report: dict = {}
    outs = P.run_planned_lanes(lanes, specs, group="t", rows=100_000, cols=100, vram_rows=100_000, facts=facts, store=store, report=report, **kw)
    return outs, report, store


def test_three_stages_on_a_big_host_run_together_and_return_in_lane_order():
    """Results are in lane order whatever the finishing order; one wave; the report carries plan, bound and realized times."""
    order = []
    done = [threading.Event() for _ in range(3)]

    def lane(i, after):
        """A lane that waits for the lane ``after`` to finish (none: runs at once), records its finish and answers; the chain fixes the finishing order, and a serial run would time out."""

        def run(_holder):
            """Wait for the predecessor, record, answer."""
            if after is not None:
                assert done[after].wait(30.0), f"lane {i} never saw lane {after} finish: the stages did not run together"
            order.append(i)
            done[i].set()
            return f"out{i}"

        return run

    outs, report, store = _run([lane(0, 2), lane(1, None), lane(2, 1)], _specs(3))
    assert outs == ["out0", "out1", "out2"] and order == [1, 2, 0]
    assert report["waves"] == [["s0", "s1", "s2"]] and report["replans"] == 0 and report["admitted"] == ["s0", "s1", "s2"]
    assert report["lower_bound"] <= report["makespan"] and report["gap"] >= 0.0
    assert [s["stage"] for s in report["stages"]] == ["s0", "s1", "s2"]
    assert all(s["realized_end"] >= s["realized_start"] for s in report["stages"])
    assert store.estimate("t:s0", "cpu", 100_000, 100) is not None  # the realized walls feed the store


def test_a_fourth_stage_starts_when_a_stage_of_the_first_wave_ends_not_when_the_wave_ends():
    """Four stages on a host with cores for three: s3 is planned for the second wave. It is admitted as soon as ONE of the first three has left (the short one), while the slow ones still run: no barrier."""
    events = []
    gate = threading.Event()

    def lane(i):
        """A lane that records its start and end (s0 waits on the gate)."""

        def run(_holder):
            """Record the start, wait on the gate when slow, record the end, answer."""
            events.append(("start", i))
            if i == 0:
                assert gate.wait(30.0), "the fourth stage never started while the slow one ran"
            events.append(("end", i))
            return i

        return run

    def lane3(_holder):
        """The fourth stage: opens the gate of the slow stage once it has started."""
        events.append(("start", 3))
        gate.set()
        events.append(("end", 3))
        return 3

    outs, report, _ = _run([lane(0), lane(1), lane(2), lane3], _specs(4), facts=ONE_CORE_SHARE)
    assert outs == [0, 1, 2, 3]
    assert len(report["waves"]) == 2 and sorted(n for w in report["waves"] for n in w) == ["s0", "s1", "s2", "s3"]
    assert events.index(("start", 3)) < events.index(("end", 0)), events  # s3 started while s0 (the slow stage of the first wave) still ran


def test_the_dispatcher_admits_in_the_planned_order_within_the_capacity():
    """``StageDispatcher``: the stages enter in the order given, a stage that does not fit waits until the running ones leave, an oversize stage enters when nothing runs."""
    from mlframe.feature_selection.filters._mrmr_fit_impl._fe_stage_dispatch import StageDispatcher

    d = StageDispatcher([1, 0, 2], [{"r": 2.0}, {"r": 1.0}, {"r": 5.0}], {"r": 2.0})
    blocked = _watch_blocking(d)
    holds = [threading.Event() for _ in range(3)]
    active: list = []
    seen: dict = {}
    entered_event = [threading.Event() for _ in range(3)]

    def worker(i):
        """Enter, record who was running, hold until released, leave."""
        d.enter(i)
        seen[i] = list(active)
        active.append(i)
        entered_event[i].set()
        assert holds[i].wait(30.0)
        active.remove(i)
        d.leave(i)

    threads = [threading.Thread(target=worker, args=(i,)) for i in (0, 1, 2)]
    for t in threads:
        t.start()
    assert entered_event[1].wait(30.0)  # s1 is first in the order and fits
    assert blocked.wait(30.0)  # a later stage found no room and waits while s1 holds its demand
    assert not entered_event[0].is_set() and not entered_event[2].is_set()
    holds[1].set()
    assert entered_event[0].wait(30.0)
    assert not entered_event[2].is_set()  # the oversize stage waits for s0, not only for s1
    holds[0].set()
    assert entered_event[2].wait(30.0)
    holds[2].set()
    for t in threads:
        t.join(30.0)
    assert d.admitted == [1, 0, 2] and seen == {1: [], 0: [], 2: []}  # each entered with nothing running: the capacity of 2 held every time
    assert not any(t.is_alive() for t in threads)


def test_the_dispatcher_reports_the_reason_that_held_a_stage_longest(monkeypatch):
    """A stage first behind the order for an instant and then behind a full resource for most of its wait is reported as held by the resource (the first reason seen was reported before).
    The dispatcher's clock is a fake one the test moves forward while the stage waits on the resource, so the measured wait does not depend on the runner's speed."""
    import types

    from mlframe.feature_selection.filters._mrmr_fit_impl import _fe_stage_dispatch
    from mlframe.feature_selection.filters._mrmr_fit_impl._fe_stage_dispatch import StageDispatcher

    clock = [100.0]
    monkeypatch.setattr(_fe_stage_dispatch, "time", types.SimpleNamespace(perf_counter=lambda: clock[0]))
    d = StageDispatcher([0, 1, 2], [{"gil": 0.5}, {"gil": 0.5}, {"gil": 0.5}], {"gil": 1.0})
    behind_order = threading.Event()
    behind_resource = threading.Event()

    class _Watched(type(d._cond)):  # type: ignore[misc]
        """A condition that says what the waiting stage waits for: the order (stage 2 not next) or the resource (stage 2 next, the lock full)."""

        def wait(self, timeout=None):
            """Report the reason of this wait, then wait."""
            (behind_resource if d._order[d._next] == 2 else behind_order).set()
            return super().wait(timeout)

    d._cond = _Watched()
    t = threading.Thread(target=lambda: (d.enter(2), d.leave(2)))
    t.start()
    assert behind_order.wait(30.0)  # stage 2 waits behind the order: stages 0 and 1 come first
    d.enter(0)
    d.enter(1)  # stage 2 is next now, but the two running stages hold the whole lock
    assert behind_resource.wait(30.0)
    with d._cond:
        clock[0] += 5.0  # five seconds pass while stage 2 waits on the lock
    d.leave(0)
    t.join(30.0)
    d.leave(1)
    assert not t.is_alive() and d.admitted == [0, 1, 2]
    seconds, why = d.waited[2]
    assert seconds == 5.0 and why == "gil", d.waited


def test_a_stage_that_leaves_with_an_error_releases_its_demand():
    """The dispatcher must not keep the demand of a stage that failed: the next stage still enters."""
    from mlframe.feature_selection.filters._mrmr_fit_impl._fe_stage_dispatch import StageDispatcher

    d = StageDispatcher([0, 1], [{"r": 2.0}, {"r": 2.0}], {"r": 2.0})
    blocked = _watch_blocking(d)
    d.enter(0)
    t = threading.Thread(target=lambda: (d.enter(1), d.leave(1)))
    t.start()
    assert blocked.wait(30.0)  # s1 is waiting in enter
    assert t.is_alive()  # s1 waits for s0
    d.leave(0)
    t.join(30.0)
    assert not t.is_alive() and d.admitted == [0, 1]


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
    """An exception in a lane surfaces to the caller (the executor's contract); the other lanes had finished."""
    done = []

    def bad(_h):
        """Fail."""
        raise KeyError("lane failed")

    with pytest.raises(KeyError):
        _run([lambda h: done.append(0), bad, lambda h: done.append(2)], _specs(3))


def test_the_planner_switch_reads_the_environment(monkeypatch):
    """``MLFRAME_FE_PLANNER=0`` disables the planner."""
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

    done = [threading.Event() for _ in range(3)]

    def stage(i, after):
        """A cascade that waits for the cascade ``after`` to finish (none: runs at once), then appends its name; the chain fixes the finishing order."""

        def run(copy):
            """Wait for the predecessor, append to the copy."""
            if after is not None:
                assert done[after].wait(30.0)
            copy.features.append(f"c{i}")
            done[i].set()
            return i

        return run

    outs = P.run_planned_cascades(est, [stage(0, 2), stage(1, None), stage(2, 1)], 100_000, 100, facts=BIG_HOST, store=StageDurationStore(None, persist=False))
    assert outs == [0, 1, 2] and est.features == ["c0", "c1", "c2"]
    assert "cascades" in est.fe_plan_report_ and est.fe_plan_report_["cascades"]["waves"]


def test_a_failing_cascade_keeps_the_stages_before_it_and_raises(monkeypatch):
    """The stages before the failing one in stage order that completed are folded into the estimator before the exception reaches the caller."""
    est = _Est()
    first_done = threading.Event()

    def ok(i):
        """A cascade that appends and returns."""

        def run(copy):
            """Append."""
            copy.features.append(f"c{i}")
            if i == 0:
                first_done.set()

        return run

    def bad(copy):
        """Fail after the first cascade finished."""
        assert first_done.wait(30.0)
        raise RuntimeError("cascade failed")

    with pytest.raises(RuntimeError):
        P.run_planned_cascades(est, [ok(0), bad, ok(2)], 100_000, 100, facts=BIG_HOST, store=StageDurationStore(None, persist=False))
    assert est.features[:1] == ["c0"]


def test_concurrent_scale_counts_only_the_stages_that_can_overlap():
    """Five stages of 300 on a card of 2200, but the cores let three run together: the scale is 2200 / 900, not 2200 / 1500."""
    demands = [{"vram0": 300.0, "cores": 3.0} for _ in range(5)]
    assert concurrent_scale(demands, {"vram0": 2200.0, "cores": 8.0}, "vram0") == pytest.approx(2200.0 / 600.0)  # two fit in 8 cores (3 + 3), a third would need 9
    assert concurrent_scale(demands, {"vram0": 2200.0, "cores": 9.0}, "vram0") == pytest.approx(2200.0 / 900.0)
    assert concurrent_scale(demands, {"vram0": 2200.0, "cores": 100.0}, "vram0") == pytest.approx(2200.0 / 1500.0)  # nothing but the memory limits it: all five
    assert concurrent_scale(demands, {"vram0": 1000.0, "cores": 100.0}, "vram0") == pytest.approx(1000.0 / 900.0)  # three fit in the memory, a fourth would not


def test_concurrent_scale_never_shrinks_a_budget():
    """A stage that fits nowhere alone, no demand and no capacity keep the scale at 1."""
    assert concurrent_scale([{"vram0": 500.0}], {"vram0": 100.0}, "vram0") == 1.0
    assert concurrent_scale([], {"vram0": 100.0}, "vram0") == 1.0
    assert concurrent_scale([{"cores": 1.0}], {"vram0": 100.0, "cores": 4.0}, "vram0") == 1.0


def test_the_runner_gets_slot_budgets_that_split_the_card_among_overlapping_stages_only():
    """Planned on a card, every stage gets its demand scaled by the stages that can run together; a host stage gets none. Three stages of the minimum size on a 3 GB card with room for all of them."""
    seen: dict = {}

    def runner(holder, lanes, weights, **kw):
        """Record the budgets and refuse the concurrent run (the lanes then run in order)."""
        seen.update(kw)
        return None

    facts = MachineFacts(cores=128, ram_free=512.0 * GB, gpus=(GpuFacts(0, 3 * GB, 6),))
    _run([lambda h: 0] * 3, _specs(3), facts=facts, runner=runner)
    budgets = seen["budgets"]
    assert len(budgets) == 3 and all(b is not None and b >= 256 << 20 for b in budgets)
    assert sum(budgets) <= 2 * GB  # the card less the cushion
    assert sum(budgets) > (3 * 256 << 20)  # more than the bare minimum: the spare memory was handed out
