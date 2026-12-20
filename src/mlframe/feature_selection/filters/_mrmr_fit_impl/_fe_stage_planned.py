"""The FE cascades and the hybrid variant lanes run on the plan of ``filters/_fe_plan`` (section 2a, item 3 of the speed plan): the machine's cards and host are modes, the stages' memory, cores and
interpreter-lock shares are cumulative resources, the durations come from the stage duration store.

The plan's placements give every stage its machine and its place in the order of planned starts. The stages run on the existing executor (``run_stages_concurrently``, each on the card the plan chose, a host
stage without a device slot) behind a dispatcher (``_fe_stage_dispatch``): a stage starts as soon as the resources its mode holds fit next to the running stages, in the order of the plan's starts, with no
barrier between the plan's waves (a stage planned for the second wave no longer waits for the slowest of the first). Every stage runs on a private copy of the estimator and the copies are folded in the fixed
stage order after the last stage, as in the all-together path, so the plan changes when and where a stage runs, never what the fit selects. The realized walls are folded into the store.

Any failure to build or solve the plan returns ``None`` before a stage has run, and the caller keeps its own path; ``MLFRAME_FE_PLANNER=0`` turns the planner off. The plan, its lower bound and gap,
and every stage's planned and realized times go to the estimator's ``fe_plan_report_`` and, when the ledger is on, to the stage ledger (events ``fe_plan:<group>:<stage>``).
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from .. import _stage_ledger as stage_ledger
from .._fe_plan import plan
from .._fe_plan._durations import StageDurationStore, get_store, stage_ram_frames, stage_seconds
from .._fe_plan._machines import MachineFacts, StageSpec, build_stage_model, decision_rows, device_of, plan_waves, probe_machine
from ._fe_stage_dispatch import StageDispatcher
from ._fe_stage_dispatch import concurrent_scale
from ._fe_stage_ram_watch import StageRamWatch
from ._fe_stage_concurrency import STAGE_VRAM_WEIGHTS, STAGE_WEIGHTS, merge_stage_state, private_copy, run_stages_concurrently, snapshot

logger = logging.getLogger(__name__)

#: The planner's time limit at fit time (the instances have three stages; the list schedule is usually optimal already).
PLAN_TIME_LIMIT_S = 0.2
CASCADE_NAMES = ("early_b", "mid_a", "mid_b")


def planner_enabled() -> bool:
    """Whether the planner places the stages (default on; ``MLFRAME_FE_PLANNER=0`` keeps the earlier scheduler)."""
    return os.environ.get("MLFRAME_FE_PLANNER", "1").strip() != "0"


class _Holder:
    """The estimator stand-in handed to ``run_stages_concurrently``: the lanes hold their own estimator copies."""


@contextlib.contextmanager
def _on_device(device: Optional[int]) -> Any:
    """Make ``device`` the current card of the calling thread for a stage that runs alone (nothing for a host stage or without cupy)."""
    if device is None:
        yield
        return
    try:
        import cupy as cp
    except ImportError:
        yield
        return
    with cp.cuda.Device(int(device)):
        yield


def _plan_report(group: str, first: Any, replans: int, stages: "dict[str, dict[str, Any]]", order: Sequence[str], waves_run: "list[list[str]]", fx: MachineFacts, rows: int, cols: int, vram_rows: int) -> dict:
    """The report of a planned run: the first plan's makespan, bound and gap, the re-plans, the realized makespan, the waves, every stage's planned and realized times and the machine."""
    return dict(
        group=group,
        makespan=float(first.makespan),
        lower_bound=float(first.lower_bound),
        gap=float(first.gap),
        status=first.status,
        solver=first.solver,
        replans=replans,
        realized_makespan=max((st["realized_end"] for st in stages.values()), default=0.0),
        waves=waves_run,
        stages=[stages[n] for n in order if n in stages],
        machines={"cores": fx.cores, "ram_free_gb": fx.ram_free / 2**30, "gpus": [{"id": g.device_id, "free_gb": g.free_bytes / 2**30, "sms": g.sms, "name": g.name} for g in fx.gpus]},
        rows=int(rows),
        cols=int(cols),
        vram_rows=int(vram_rows),
    )


def _slot_budgets(machines: Sequence[str], demands: Sequence[Mapping[str, float]], capacity: Mapping[str, float]) -> "list[int | None]":
    """The pool budget of every stage's device slot: its planned memory demand scaled by what the stages that can run together leave of the card (``None`` for a host stage).

    The memory of a card used to be split among all the stages placed on it, but the dispatcher runs a few of them at a time (cores and the interpreter lock bound it), so each pool got a fraction of what it
    may use and a stage that needed a 120 MB block beside 240 MB it held ran out of memory and fell back to the host."""
    out: "list[int | None]" = []
    for m, d in zip(machines, demands):
        dev = device_of(m)
        if dev is None:
            out.append(None)
            continue
        res = f"vram{dev}"
        group = [dd for mm, dd in zip(machines, demands) if mm == m]
        out.append(int(float(d.get(res, 0.0)) * concurrent_scale(group, capacity, res)))
    return out


def _reclaimable_bytes() -> int:
    """The device bytes the fit holds and would give a dispatch (``device_reclaimable_bytes``), for the planner's log: the room the plan does not count."""
    from .._fe_gpu_vram import device_reclaimable_bytes

    return device_reclaimable_bytes()


def _store_name(group: str, spec: StageSpec) -> str:
    """The store key of a stage: its group and name, plus its input placement when the inputs start on the device (a wall measured with resident inputs holds no upload, so it is kept apart)."""
    base = f"{group}:{spec.name}"
    return base if spec.input_residency == "host" else f"{base}<{spec.input_residency}"


def run_planned_lanes(
    lanes: Sequence[Callable[[Any], Any]],
    specs: Sequence[StageSpec],
    *,
    group: str,
    rows: int,
    cols: int,
    vram_rows: int,
    facts: Optional[MachineFacts] = None,
    store: Optional[StageDurationStore] = None,
    report: Optional[dict] = None,
    runner: Callable[..., Any] = run_stages_concurrently,
) -> "list[Any] | None":
    """The results of ``lanes`` (in lane order) run on the plan of ``specs``, or ``None`` when no plan could be made (nothing ran).

    A lane is called with a stand-in estimator and must keep its own state (the callers fold it in their fixed order). ``report`` receives the plan and the realized times.
    """
    names = [s.name for s in specs]
    if len(lanes) != len(specs) or len(set(names)) != len(names):
        raise ValueError("one spec with a distinct name per lane")
    try:
        st = store if store is not None else get_store()
        fx = probe_machine() if facts is None else facts

        def seconds(spec: StageSpec, kind: str) -> "tuple[float, str]":
            """The stage's planned wall from the store, a KTC prior or its reference."""
            return stage_seconds(_store_name(group, spec), kind, rows, cols, spec.reference_s, store=st)

        def ram_frames(spec: StageSpec, kind: str) -> float:
            """The frames of host RAM the stage is planned to hold: its measured peak from the store, else the spec's prior."""
            return stage_ram_frames(_store_name(group, spec), kind, rows, cols, spec.ram_frames, store=st)[0]

        def busy_share(spec: StageSpec, kind: str) -> "float | None":
            """The share of a card's busy time the stage holds: measured, else none."""
            return st.busy_share(_store_name(group, spec), kind, rows, cols)

        model = build_stage_model(specs, fx, rows=rows, cols=cols, vram_rows=vram_rows, seconds=seconds, ram_frames=ram_frames, busy_share=busy_share)
        current = plan(model.instance, time_limit_s=PLAN_TIME_LIMIT_S)
    except Exception as exc:
        logger.warning("FE planner (%s): no plan (%s: %s); the earlier scheduler runs the stages", group, type(exc).__name__, exc)
        return None
    first = current
    sources = dict(model.sources)
    epoch0 = time.time()
    walls: "dict[int, tuple[float, float]]" = {}
    durations: "dict[int, float]" = {}
    index = {n: i for i, n in enumerate(names)}
    by_task = model.instance.by_name()
    placements = [current.placements[n] for n in names]
    machines = [pl.machine for pl in placements]
    planned = [max(pl.end - pl.start, 1e-3) for pl in placements]
    order = [index[p.task] for p in sorted(current.placements.values(), key=lambda p: (p.start, index[p.task]))]
    planned_waves = [[names[i] for i in w] for w in plan_waves(list(current.placements.values()), names)]
    demands = [next((dict(m.demand) for m in by_task[n].modes if m.machine == machines[i]), {}) for i, n in enumerate(names)]
    dispatcher = StageDispatcher(order, demands, model.instance.capacity, durations=planned)
    watch = StageRamWatch()
    budgets = _slot_budgets(machines, demands, model.instance.capacity)

    def timed(i: int, gate: bool) -> Callable[[Any], Any]:
        """Lane ``i`` with its epoch start and end recorded; ``gate`` makes it wait for its turn in the dispatcher first (the start is taken after the wait: the wall is the stage's work)."""

        def run(holder: Any) -> Any:
            """Wait for the turn, run the lane and time it."""
            if gate:
                dispatcher.enter(i)
            t0 = time.time()
            p0 = time.perf_counter()
            watch.start(i)
            try:
                return lanes[i](holder)
            finally:
                walls[i] = (t0, time.time())
                durations[i] = time.perf_counter() - p0  # the wall from the monotonic clock: time.time() steps by ~15 ms on Windows and reads 0 for a short lane
                watch.stop(i)
                if gate:
                    dispatcher.leave(i)

        return run

    with watch:
        outs = _run_lanes(lanes, timed, runner, planned, specs, rows, machines, budgets, order)
    cells_bytes = float(max(1, rows)) * float(max(1, cols)) * 4.0
    peaks: "dict[str, float]" = {}
    busy: "dict[str, float]" = {}
    stages: "dict[str, dict[str, Any]]" = {}
    wave_of = {n: w for w, wave in enumerate(planned_waves) for n in wave}
    for i, n in enumerate(names):
        t0, t1 = walls[i]
        pl = placements[i]
        kind = "cpu" if device_of(machines[i]) is None else "gpu"
        st.record(_store_name(group, specs[i]), kind, durations.get(i, t1 - t0), rows, cols)
        peak = watch.peak_bytes(i)
        if peak is not None:
            st.record_ram(_store_name(group, specs[i]), kind, peak / cells_bytes, rows, cols, alone=watch.alone(i))
            peaks[n] = round(peak / 2**30, 2)
        share = watch.busy_share(i)
        if share is not None:
            st.record_busy(_store_name(group, specs[i]), kind, share, rows, cols, alone=watch.alone(i))
            busy[n] = round(share, 2)
        stages[n] = {
            "stage": n,
            "machine": machines[i],
            "planned_start": pl.start,
            "planned_end": pl.end,
            "realized_start": t0 - epoch0,
            "realized_end": t1 - epoch0,
            "source": sources.get(n, ""),
            "ram_demand_gb": float(demands[i].get("ram", 0.0)) / 2**30,
            "ram_peak_gb": None if peak is None else peak / 2**30,
            "busy_planned": float(demands[i].get(next((r for r in demands[i] if r.startswith("busy")), ""), 0.0)),
            "busy_measured": busy.get(n),
        }
        stage_ledger.record(f"fe_plan:{group}:{n}", t0, t1, device=machines[i], plan_machine=machines[i], planned_start=epoch0 + pl.start, planned_end=epoch0 + pl.end, wave=wave_of.get(n, 0))
    if report is not None:
        report.update(_plan_report(group, first, 0, stages, names, planned_waves, fx, rows, cols, vram_rows))
        report["admitted"] = [names[i] for i in dispatcher.admitted]
        report["waited"] = {names[i]: (round(sec, 2), why) for i, (sec, why) in dispatcher.waited.items()}
    logger.info(
        "FE planner (%s): planned waves %s on %s run without a barrier, planned makespan %.1f s (lower bound %.1f s, %s); room at plan time (GB): %s",
        group,
        planned_waves,
        dict(zip(names, machines)),
        first.makespan,
        first.lower_bound,
        first.status,
        dict({k: round(float(v) / 2**30, 2) for k, v in model.instance.capacity.items() if k == "ram" or k.startswith("vram")}, reclaimable=round(_reclaimable_bytes() / 2**30, 2)),
    )
    logger.info("FE planner (%s): stages held at the dispatcher (seconds, what held them): %s", group, {names[i]: (round(sec, 1), why) for i, (sec, why) in dispatcher.waited.items() if sec >= 0.5})
    logger.info(
        "FE planner (%s): host RAM planned / measured per stage (GB): %s; card busy share planned / measured: %s; admitted out of the planned order: %s",
        group,
        {n: (round(float(demands[i].get("ram", 0.0)) / 2**30, 2), peaks.get(n)) for i, n in enumerate(names)},
        {n: (stages[n]["busy_planned"], busy.get(n)) for n in names},
        [names[i] for i in dispatcher.backfilled],
    )
    return outs


def _run_lanes(
    lanes: Sequence[Callable[[Any], Any]],
    timed: Callable[[int, bool], Callable[[Any], Any]],
    runner: Callable[..., Any],
    planned: Sequence[float],
    specs: Sequence[StageSpec],
    rows: int,
    machines: Sequence[str],
    budgets: "list[int | None]",
    order: Sequence[int],
) -> "list[Any]":
    """The lanes' results in lane order: on the concurrent executor behind the dispatcher, else (no executor, or one stage) one after the other in the planned order on this thread."""
    outs: "list[Any] | None" = None
    if len(lanes) > 1:
        outs = runner(
            _Holder(),
            [timed(i, True) for i in range(len(lanes))],
            planned,
            vram_weights=[float(specs[i].vram_mb) for i in range(len(lanes))],
            n_rows=int(rows),
            devices=[device_of(m) for m in machines],
            budgets=budgets,
        )
    if outs is None:
        outs = []
        for i in order:  # no concurrent executor (or one stage): one after the other in the planned order on this thread
            with _on_device(device_of(machines[i])):
                outs.append((i, timed(i, False)(_Holder())))
        outs = [o for _, o in sorted(outs, key=lambda t: t[0])]
    return outs


def _set_report(estimator: Any, group: str, report: dict) -> None:
    """Store ``report`` under ``group`` in the estimator's ``fe_plan_report_`` (a new dict, so a copy-and-merge sees the change)."""
    current = getattr(estimator, "fe_plan_report_", None)
    merged = dict(current) if isinstance(current, dict) else {}
    merged[group] = report
    estimator.fe_plan_report_ = merged


def cascade_specs() -> "list[StageSpec]":
    """The three later FE cascades with their reference walls and device peaks."""
    return [StageSpec(n, float(w), float(v)) for n, w, v in zip(CASCADE_NAMES, STAGE_WEIGHTS, STAGE_VRAM_WEIGHTS)]


def run_planned_cascades(estimator: Any, stages: Sequence[Callable[[Any], Any]], n_rows: int, n_cols: int, **kw: Any) -> "list[Any] | None":
    """The results of the cascades early_b, mid_a and mid_b run on the plan, their state folded into ``estimator`` in stage order; ``None`` when there is no plan (nothing ran, nothing changed).

    A stage that raises is raised after the state of the stages before it in stage order that completed is folded, as the concurrent executor does."""
    base = snapshot(estimator)
    copies = [private_copy(estimator) for _ in stages]
    started: "set[int]" = set()
    completed: "set[int]" = set()

    def lane(i: int) -> Callable[[Any], Any]:
        """Cascade ``i`` on its own copy."""

        def run(_holder: Any) -> Any:
            """Run the cascade on its copy."""
            started.add(i)
            out = stages[i](copies[i])
            completed.add(i)
            return out

        return run

    report: dict = {}
    try:
        outs = run_planned_lanes(
            [lane(i) for i in range(len(stages))],
            cascade_specs()[: len(stages)],
            group="cascades",
            rows=n_rows,
            cols=n_cols,
            vram_rows=decision_rows(estimator, n_rows),
            report=report,
            **kw,
        )
    except BaseException:
        failed = min((i for i in started if i not in completed), default=len(stages))
        merge_stage_state(estimator, base, [copies[j] for j in sorted(completed) if j < failed])
        raise
    if outs is None:
        return None
    merge_stage_state(estimator, base, copies)
    _set_report(estimator, "cascades", report)
    return outs


__all__ = ["cascade_specs", "planner_enabled", "run_planned_cascades", "run_planned_lanes"]
