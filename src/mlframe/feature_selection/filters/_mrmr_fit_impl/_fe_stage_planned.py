"""The FE cascades and the hybrid variant lanes run on the plan of ``filters/_fe_plan`` (section 2a, item 3 of the speed plan): the machine's cards and host are modes, the stages' memory, cores and
interpreter-lock shares are cumulative resources, the durations come from the stage duration store.

The plan's placements become waves: the stages planned to start together run side by side on the existing executor (``run_stages_concurrently``, each on the card the plan chose, a host stage without a
device slot), the waves one after the other. Every stage runs on a private copy of the estimator and the copies are folded in the fixed stage order after the last wave, as in the all-together path,
so the plan changes when and where a stage runs, never what the fit selects. After every wave the realized walls are folded into the store; when one deviates from its planned duration by more than
the tolerance (``MLFRAME_FE_PLAN_REPLAN_TOL``, default 0.5 = 50 percent) the remaining stages are planned again with their durations corrected by the median deviation (a rolling horizon).

Any failure to build or solve the plan returns ``None`` before a stage has run, and the caller keeps its own path; ``MLFRAME_FE_PLANNER=0`` turns the planner off. The plan, its lower bound and gap,
and every stage's planned and realized times go to the estimator's ``fe_plan_report_`` and, when the ledger is on, to the stage ledger (events ``fe_plan:<group>:<stage>``).
"""

from __future__ import annotations

import contextlib
import logging
import os
import statistics
import time
from typing import Any, Callable, Optional, Sequence

from .. import _stage_ledger as stage_ledger
from .._fe_plan import plan
from .._fe_plan._durations import StageDurationStore, get_store, stage_seconds
from .._fe_plan._machines import MachineFacts, StageSpec, build_stage_model, decision_rows, device_of, plan_waves, probe_machine
from ._fe_stage_concurrency import STAGE_VRAM_WEIGHTS, STAGE_WEIGHTS, merge_stage_state, private_copy, run_stages_concurrently, snapshot

logger = logging.getLogger(__name__)

#: The planner's time limit at fit time (the instances have three stages; the list schedule is usually optimal already).
PLAN_TIME_LIMIT_S = 0.2
#: Relative deviation of a realized wall from its planned duration that triggers a re-plan of the remaining stages.
DEFAULT_REPLAN_TOLERANCE = 0.5
CASCADE_NAMES = ("early_b", "mid_a", "mid_b")


def planner_enabled() -> bool:
    """Whether the planner places the stages (default on; ``MLFRAME_FE_PLANNER=0`` keeps the earlier scheduler)."""
    return os.environ.get("MLFRAME_FE_PLANNER", "1").strip() != "0"


def replan_tolerance() -> float:
    """The relative deviation that triggers a re-plan (``MLFRAME_FE_PLAN_REPLAN_TOL``)."""
    raw = os.environ.get("MLFRAME_FE_PLAN_REPLAN_TOL", "").strip()
    try:
        return max(0.0, float(raw)) if raw else DEFAULT_REPLAN_TOLERANCE
    except ValueError:
        return DEFAULT_REPLAN_TOLERANCE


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


def _needs_replan(ratios: Sequence[float], tolerance: float) -> bool:
    """Whether a realized-to-planned ratio of the wave lies outside ``1 +- tolerance``."""
    return any(abs(r - 1.0) > tolerance for r in ratios)


def _replan(group: str, specs: Sequence[StageSpec], remaining: "list[int]", scale: "list[float]", ratios: Sequence[float], tol: float, facts: Optional[MachineFacts], rows: int, cols: int, vram_rows: int, seconds: Any) -> Any:
    """The plan of the stages ``remaining`` after a wave whose walls deviated: their durations corrected by the median realized-to-planned ratio (``scale`` is updated), the machine probed again
    unless ``facts`` are given; ``None`` when it fails (the plan in force stays valid, its remaining placements are still feasible)."""
    correction = float(statistics.median(ratios))
    for i in remaining:
        scale[i] *= correction
    try:
        fx2 = facts if facts is not None else probe_machine()
        sub = build_stage_model([specs[i] for i in remaining], fx2, rows=rows, cols=cols, vram_rows=vram_rows, seconds=seconds, scale=[scale[i] for i in remaining])
        renewed = plan(sub.instance, time_limit_s=PLAN_TIME_LIMIT_S)
    except Exception as exc:
        logger.warning("FE planner (%s): re-plan failed (%r); the first plan continues", group, exc)
        return None
    logger.info("FE planner (%s): realized/planned walls %s beyond +-%.0f%%; the remaining %d stages re-planned", group, [round(r, 2) for r in ratios], 100 * tol, len(remaining))
    return renewed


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
    tolerance: Optional[float] = None,
    report: Optional[dict] = None,
    runner: Callable[..., Any] = run_stages_concurrently,
) -> "list[Any] | None":
    """The results of ``lanes`` (in lane order) run on the plan of ``specs``, or ``None`` when no plan could be made (nothing ran).

    A lane is called with a stand-in estimator and must keep its own state (the callers fold it in their fixed order). ``report`` receives the plan and the realized times."""
    names = [s.name for s in specs]
    if len(lanes) != len(specs) or len(set(names)) != len(names):
        raise ValueError("one spec with a distinct name per lane")
    probe = facts is None
    tol = replan_tolerance() if tolerance is None else float(tolerance)
    try:
        st = store if store is not None else get_store()
        fx = probe_machine() if facts is None else facts

        def seconds(spec: StageSpec, kind: str) -> "tuple[float, str]":
            """The stage's planned wall from the store, a KTC prior or its reference."""
            return stage_seconds(f"{group}:{spec.name}", kind, rows, cols, spec.reference_s, store=st)

        model = build_stage_model(specs, fx, rows=rows, cols=cols, vram_rows=vram_rows, seconds=seconds)
        current = plan(model.instance, time_limit_s=PLAN_TIME_LIMIT_S)
    except Exception as exc:
        logger.warning("FE planner (%s): no plan (%s: %s); the earlier scheduler runs the stages", group, type(exc).__name__, exc)
        return None
    first = current
    sources = dict(model.sources)
    outs: "list[Any]" = [None] * len(lanes)
    stages: "dict[str, dict[str, Any]]" = {}
    waves_run: "list[list[str]]" = []
    replans = 0
    remaining = list(range(len(lanes)))
    scale = [1.0] * len(lanes)
    epoch0 = time.time()
    offset = 0.0  # the plan in force started this many seconds after epoch0
    walls: "dict[int, tuple[float, float]]" = {}

    def timed(i: int) -> Callable[[Any], Any]:
        """Lane ``i`` with its epoch start and end recorded."""

        def run(holder: Any) -> Any:
            """Run the lane and time it."""
            t0 = time.time()
            try:
                return lanes[i](holder)
            finally:
                walls[i] = (t0, time.time())

        return run

    while remaining:
        # a plan kept after a wave (no re-plan) still holds the stages that ran: the next wave is read off the placements of the remaining ones
        left = {names[i] for i in remaining}
        wave_local = plan_waves([p for p in current.placements.values() if p.task in left], [names[i] for i in remaining])[0]
        wave = [remaining[j] for j in wave_local]
        machines = [current.placements[names[i]].machine for i in wave]
        planned = [current.placements[names[i]].end - current.placements[names[i]].start for i in wave]
        together = None
        if len(wave) > 1:
            together = runner(
                _Holder(),
                [timed(i) for i in wave],
                [max(p, 1e-3) for p in planned],
                vram_weights=[float(specs[i].vram_mb) for i in wave],
                n_rows=int(rows),
                devices=[device_of(m) for m in machines],
            )
        if together is None:
            together = []
            for i, m in zip(wave, machines):
                with _on_device(device_of(m)):
                    together.append(timed(i)(_Holder()))
        waves_run.append([names[i] for i in wave])
        ratios = []
        for i, m, out, p_dur in zip(wave, machines, together, planned):
            outs[i] = out
            t0, t1 = walls[i]
            pl = current.placements[names[i]]
            kind = "cpu" if device_of(m) is None else "gpu"
            st.record(f"{group}:{names[i]}", kind, t1 - t0, rows, cols)
            ratios.append((t1 - t0) / p_dur if p_dur > 0 else 1.0)
            stages[names[i]] = {
                "stage": names[i],
                "machine": m,
                "planned_start": offset + pl.start,
                "planned_end": offset + pl.end,
                "realized_start": t0 - epoch0,
                "realized_end": t1 - epoch0,
                "source": sources.get(names[i], ""),
            }
            stage_ledger.record(
                f"fe_plan:{group}:{names[i]}", t0, t1, device=m, plan_machine=m, planned_start=epoch0 + offset + pl.start, planned_end=epoch0 + offset + pl.end, wave=len(waves_run) - 1
            )
        remaining = [i for i in remaining if i not in wave]
        if not remaining:
            break
        if _needs_replan(ratios, tol):
            renewed = _replan(group, specs, remaining, scale, ratios, tol, fx if not probe else None, rows, cols, vram_rows, seconds)
            if renewed is not None:
                current, offset, replans = renewed, time.time() - epoch0, replans + 1
    if report is not None:
        report.update(_plan_report(group, first, replans, stages, names, waves_run, fx, rows, cols, vram_rows))
    logger.info("FE planner (%s): waves %s, planned makespan %.1f s (lower bound %.1f s, %s)", group, waves_run, first.makespan, first.lower_bound, first.status)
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


__all__ = ["cascade_specs", "planner_enabled", "replan_tolerance", "run_planned_cascades", "run_planned_lanes"]
