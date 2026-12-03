"""The plan of the whole fit as a chain of stages on the machines (cpu, every visible card): where each stage runs and, from it, where its data lives.

The planner of ``_machines`` places the independent FE stages of one group. The residency of a fit is the same problem one level up: the stages of the fit follow one another (early_a, the cascades, the pair
search, the tail), each can run on the host or on a card, a card needs its working set in free VRAM, and a change of side between two stages pays the transfer of the frame. The planner solves that chain with
the durations it knows: the store's measured walls of this machine, else the reference walls with the host mode ``HOST_SLOWDOWN`` times slower. A machine whose card is weak or small, or whose host is strong,
gets host stages as soon as the store has measured them there; a machine like the development one gets one card for the whole chain, which is what ``resident`` reports.

The plan changes where a stage's kernels are asked to run and where their results stay (``_fit_residency.default_placement``), never what the fit selects.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from ._durations import StageDurationStore, get_store, stage_seconds
from ._machines import HOST_SLOWDOWN, MIN_STAGE_BYTES, VRAM_CUSHION_BYTES, VRAM_MEASURED_ROWS, MachineFacts, transfer_seconds
from ._model import Instance, Mode, Task
from ._solve import plan

logger = logging.getLogger(__name__)

#: The planner's time limit for the chain (four tasks: the list schedule is usually optimal already).
PLAN_TIME_LIMIT_S = 0.2


@dataclass(frozen=True)
class ChainStage:
    """A stage of the chain: its name (the store key is ``fit:<name>``), its reference wall (seconds at 100000 x 100), its device peak (MB at 50000 rows) and the names of the execution-log intervals that belong to it
    (``heads`` carry its wall, ``prefixes`` tell which stage an open interval is in)."""

    name: str
    reference_s: float
    vram_mb: float
    heads: "tuple[str, ...]"
    prefixes: "tuple[str, ...]"


#: The fit's stages in order. Reference walls and peaks are those of the stage timelines of the 100000 x 100 fits (early_a about 25 s, the three cascades 66 s serial, the pair search with its materialisation and the
#: tail of the support assignment); the store replaces them with this machine's walls after the first fits.
CHAIN: "tuple[ChainStage, ...]" = (
    ChainStage("early_a", 25.0, 486.0, ("stage:early_a_part1_variants_and_greedy", "stage:early_a_part2_univariate_and_extra"), ("stage:early_a", "stage:hybrid_variants")),
    ChainStage("cascades", 40.0, 461.0, ("stage:cascade_early_b", "stage:cascade_mid_a", "stage:cascade_mid_b"), ("stage:cascade_",)),
    ChainStage("fe_step", 30.0, 400.0, ("stage:fe_step",), ("stage:fe_step", "stage:check_prospective_pairs", "stage:score_one_pair", "stage:materialise_and_finalise", "stage:pair_")),
    ChainStage("tail", 20.0, 300.0, ("stage:assign_support_tail",), ("stage:assign_support_tail", "stage:unary_credit", "stage:credit_", "stage:target_transform", "stage:support_fe_max_steps_pass")),
)


@dataclass
class FitChainPlan:
    """The planned machine of every stage of the chain, the plan's makespan, its status and where each duration came from."""

    machines: "dict[str, str]" = field(default_factory=dict)
    makespan: float = 0.0
    status: str = ""
    sources: "dict[str, str]" = field(default_factory=dict)
    durations: "dict[str, dict[str, float]]" = field(default_factory=dict)

    @property
    def resident(self) -> bool:
        """Whether every stage is planned on a card (so no stage keeps its data in host RAM)."""
        return bool(self.machines) and all(m.startswith("gpu") for m in self.machines.values())


def store_name(stage: str) -> str:
    """The store key of a chain stage."""
    return f"fit:{stage}"


def stage_of_interval(name: str) -> "Optional[ChainStage]":
    """The chain stage an execution-log interval named ``name`` belongs to (by prefix), or ``None``."""
    for stage in CHAIN:
        if any(name.startswith(p) for p in stage.prefixes):
            return stage
    return None


def build_chain_instance(facts: MachineFacts, rows: int, cols: int, vram_rows: int, *, store: "Optional[StageDurationStore]" = None) -> "tuple[Instance, dict[str, str], dict[str, dict[str, float]]]":
    """The chain as a scheduling instance: a task per stage after the previous one, a host mode and a mode on every card that holds the stage's working set, the frame's transfer between sides."""
    cells_bytes = float(max(1, rows)) * float(max(1, cols)) * 4.0
    capacity: "dict[str, float]" = {"cores": float(max(1, facts.cores)), "gil": 1.0}
    for g in facts.gpus:
        capacity[f"vram{g.device_id}"] = float(max(0, int(g.free_bytes) - VRAM_CUSHION_BYTES))
    top_sms = max((max(1, g.sms) for g in facts.gpus), default=1)
    tasks: "list[Task]" = []
    sources: "dict[str, str]" = {}
    durations: "dict[str, dict[str, float]]" = {}
    previous: "tuple[str, ...]" = ()
    for stage in CHAIN:
        key = store_name(stage.name)
        gpu_s, gpu_src = stage_seconds(key, "gpu", rows, cols, stage.reference_s, store=store)
        cpu_s, cpu_src = stage_seconds(key, "cpu", rows, cols, stage.reference_s, store=store)
        if cpu_src == "reference":
            cpu_s = gpu_s * HOST_SLOWDOWN  # not measured on the host: slower than the card until the store holds a host wall
        need = max(float(MIN_STAGE_BYTES), stage.vram_mb * float(1 << 20) * max(1.0, float(vram_rows) / VRAM_MEASURED_ROWS))
        modes = [Mode("cpu", cpu_s, {"cores": max(1.0, float(capacity["cores"]) / 2.0), "gil": 1.0})]
        if facts.gpus:
            modes.extend(
                Mode(f"gpu{g.device_id}", gpu_s * top_sms / max(1, g.sms), {"cores": 1.0, "gil": 1.0, f"vram{g.device_id}": need})
                for g in facts.gpus
                if need <= capacity[f"vram{g.device_id}"]
            )
        sources[stage.name] = f"gpu:{gpu_src},cpu:{cpu_src}"
        durations[stage.name] = {"gpu": float(gpu_s), "cpu": float(cpu_s)}
        tasks.append(Task(stage.name, tuple(modes), previous))
        previous = (stage.name,)
    machines = ["cpu"] + [f"gpu{g.device_id}" for g in facts.gpus]
    transfer = {(a, b): transfer_seconds(cells_bytes, "device" if a.startswith("gpu") else "host", b) for a in machines for b in machines if a != b and (a.startswith("gpu") != b.startswith("gpu"))}
    return Instance(tuple(tasks), capacity, transfer), sources, durations


def plan_fit_chain(facts: MachineFacts, rows: int, cols: int, vram_rows: "Optional[int]" = None, *, store: "Optional[StageDurationStore]" = None) -> FitChainPlan:
    """Plan the chain of the fit on ``facts``: the machine of every stage."""
    instance, sources, durations = build_chain_instance(facts, rows, cols, int(vram_rows if vram_rows is not None else rows), store=store if store is not None else get_store())
    result = plan(instance, time_limit_s=PLAN_TIME_LIMIT_S, prefer="auto")
    return FitChainPlan(
        machines={name: p.machine for name, p in result.placements.items()},
        makespan=float(result.makespan),
        status=str(result.status),
        sources=sources,
        durations=durations,
    )


def record_chain_walls(events: "list[dict]", machines: "dict[str, str]", rows: int, cols: int, *, store: "Optional[StageDurationStore]" = None) -> None:
    """Fold the realized walls of the chain stages of a fit (the head intervals of ``events``, the execution log of the fit) into the store under the kind of machine each ran on."""
    s = store if store is not None else get_store()
    for stage in CHAIN:
        wall = sum(float(e.get("wall_s", 0.0)) for e in events if e.get("name") in stage.heads and e.get("thread_name") == "MainThread")
        if wall > 0.0 and stage.name in machines:
            s.record(store_name(stage.name), "gpu" if machines[stage.name].startswith("gpu") else "cpu", wall, rows, cols)


__all__ = ["CHAIN", "ChainStage", "FitChainPlan", "plan_fit_chain", "record_chain_walls", "stage_of_interval", "store_name", "build_chain_instance"]
