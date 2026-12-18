"""The machines of a fit and the scheduling instance of a set of independent FE stages on them (section 2a, item 2 of the speed plan).

A machine is the host (``"cpu"``) or one visible GPU (``"gpu{d}"``). The cumulative resources are the free memory of every card (``vram{d}``, its free bytes less a cushion), the free host RAM
(``ram``), the logical cores (``cores``) and the interpreter lock (``gil``, capacity 1). A stage has a mode on every card whose free memory holds its VRAM need; it has a host mode only when no card
can hold it (or there is no card), since the cascades' own device paths cannot be told to stay on the host. The VRAM need of a stage is its measured peak (MB at 50000 rows) scaled by the DECISION
rows of the fit (the shared FE subsample the families score on), not by ``len(X)``: scaling by the full rows over-estimated the need tenfold at 1M rows and refused every overlap on a 4 GB card
(PLAN-SPEED-22, 41). Each stage holds a third of the cores and of the interpreter lock: three stages may overlap, four may not (PLAN-SPEED-41 measured the four-lane overlap slower on 4 cores).
"""

from __future__ import annotations

import logging
import math
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from mlframe.utils.log_throttle import log_throttle

from ._model import Instance, Mode, Task

logger = logging.getLogger(__name__)

#: Device memory kept free beside the planned stages: a gigabyte, four times the cushion of ``plan_stage_slots`` (256 MB). On a 4 GB card mid-fit this leaves the plans no room
#: (100000 x 10000: ``vram0: 0.0``), so the stages run as host stages on the shared default pool, which the device caches give memory back to under pressure.
#: bench-attempt-rejected (2026-12-18): the 256 MB cushion plus the bytes the caches would give back (``device_reclaimable_bytes``) as room put every stage of the hybrid and cascade
#: plans into a card slot with a private pool capped at its budget; the slots split the card, a 1.2 GB upload failed under a 1.09 GB slot limit, dispatches outside the slots saw 0 MB free
#: and ran on the CPU (batched CMI, pair MI, resident candidate MI), routing took 242 s against 46 s, and the 100000 x 10000 fit was stopped by the low-memory guard at 973 s against 660 s.
VRAM_CUSHION_BYTES = 1 << 30
#: The smallest budget of a stage slot (``_fe_device_scheduler.MIN_STAGE_BUDGET_BYTES``).
MIN_STAGE_BYTES = 256 << 20
#: Rows the stage VRAM peaks were measured at.
VRAM_MEASURED_ROWS = 50_000
#: The share of the cores and of the interpreter lock one stage holds.
STAGE_SHARE = 1.0 / 3.0  # bench-attempt-rejected (2026-12-07): 1/5 lets more stages in at once, 100000 x 500 wall 115.7 / 113.7 s against 112.7-114.0 s at 1/3, GPU 33.5% against 31-35%: the lock share is not what limits the wall
#: A host mode on a machine with cards runs this many times longer than the stage's device estimate, until the store has measured it.
HOST_SLOWDOWN = 2.0


@dataclass(frozen=True)
class GpuFacts:
    """A visible card: its index, the bytes the fit can still use on it, its SM count and name."""

    device_id: int
    free_bytes: int
    sms: int = 1
    name: str = ""


@dataclass(frozen=True)
class MachineFacts:
    """The host: logical cores, free RAM in bytes and the visible cards."""

    cores: int
    ram_free: float
    gpus: tuple[GpuFacts, ...] = ()


#: The frames of host RAM one stage is planned to hold. 4/3 (the three cascades together hold about four frames, measured before the int8 bin pool and the lazy columns) kept every pair of
#: cascades apart at 500000 x 1000: 161 s of early_b, mid_a and mid_b one after another. At 0.8 (about 2.4 frames for three, the working set measured at that size) the planner ran early_b and mid_a together
#: (121 s for the three) and the fit took 694.0 s against 741.6 and 743.6 s; the lowest commit headroom was 2.24 GB (1.38 GB in the serial runs), no allocation failure. The planner still runs two stages side
#: by side only when their demand fits the RAM free at that moment.
DEFAULT_RAM_FRAMES = 0.8


def default_ram_frames() -> float:
    """The RAM a stage is planned to hold, in frames of the fit: ``MLFRAME_FE_STAGE_RAM_FRAMES`` (a positive number) or ``DEFAULT_RAM_FRAMES``; a bad value keeps the default."""
    raw = os.environ.get("MLFRAME_FE_STAGE_RAM_FRAMES", "").strip()
    if not raw:
        return DEFAULT_RAM_FRAMES
    try:
        value = float(raw)
    except ValueError:
        logger.warning("MLFRAME_FE_STAGE_RAM_FRAMES=%r is not a number; keeping %.2f", raw, DEFAULT_RAM_FRAMES)
        return DEFAULT_RAM_FRAMES
    return value if value > 0.0 else DEFAULT_RAM_FRAMES


@dataclass(frozen=True)
class StageSpec:
    """A stage to plan: its name (the store key), its reference wall (seconds at 100000 x 100), its device peak (MB at 50000 rows) and the frames of host RAM it holds."""

    name: str
    reference_s: float
    vram_mb: float
    ram_frames: float = field(default_factory=lambda: default_ram_frames())
    share: float = STAGE_SHARE
    #: Where the stage's inputs live when it starts (``"host"`` or ``"device"``) and how many frames of the fit they are: a mode on the other side pays their transfer (see :func:`transfer_seconds`).
    input_residency: str = "host"
    input_frames: float = 1.0


@dataclass
class StageModel:
    """The instance of a stage set and what it was built from (the source of every duration, the facts)."""

    instance: Instance
    sources: "dict[str, str]" = field(default_factory=dict)
    facts: Optional[MachineFacts] = None


def probe_machine() -> MachineFacts:
    """The facts of this host now: ``os.cpu_count()``, the free RAM and every visible card's free memory (driver free plus the default pool's cached blocks) and SM count."""
    from mlframe.system import host_memory

    cores = int(os.cpu_count() or 1)
    try:
        ram = float(host_memory()[0])
    except Exception as exc:  # an unreadable RAM figure: assume room for one stage at a time, the sequential order
        logger.warning("planner: free RAM unreadable (%r); planning with no room beyond one stage at a time", exc)
        ram = 0.0
    gpus: list[GpuFacts] = []
    try:
        import cupy as cp

        from .._fe_device_scheduler import _device_facts

        for d, free_b, sms in _device_facts(cp, None):
            try:
                name = str(cp.cuda.runtime.getDeviceProperties(d).get("name", b"").decode(errors="replace"))
            except Exception as exc:  # best-effort: the name is for the report only
                log_throttle(logger, "planner_card_name", logging.WARNING, "planner: the name of card %s is unreadable (%r); the report shows it unnamed", d, exc)
                name = ""
            gpus.append(GpuFacts(int(d), int(free_b), int(sms), name))
    except Exception as exc:  # no cupy or no device: a host-only machine
        logger.debug("planner: no usable card (%r)", exc)
    return MachineFacts(cores=cores, ram_free=ram, gpus=tuple(gpus))


def decision_rows(estimator: Any, n_rows: int) -> int:
    """The rows the FE families score on: the shared FE subsample when the fit drew one, else the subsample size the estimator would draw, else ``n_rows``."""
    n = int(n_rows)
    idx = getattr(estimator, "_fe_shared_subsample_idx", None)
    if idx is not None:
        try:
            return max(1, min(n, len(idx)))
        except TypeError:
            pass
    size = None
    resolver = getattr(estimator, "_default_screen_subsample_n", None)
    try:
        if callable(resolver):
            size = resolver()
        if size is None:
            size = getattr(estimator, "fe_check_pairs_subsample_n", None)
        if size is not None and int(size) > 0:
            return max(1, min(n, int(size)))
    except Exception as exc:  # an unusual estimator: the full rows, the conservative answer
        logger.debug("planner: subsample size unreadable (%r)", exc)
    return max(1, n)


#: Host <-> device bandwidth assumed when it cannot be measured (bytes/s; PCIe 3.0 x16 effective, pageable memory).
DEFAULT_LINK_BYTES_PER_S = 6.0e9
_LINK: "dict[str, float]" = {}
_LINK_LOCK = threading.Lock()


def link_bytes_per_s(direction: str) -> float:
    """The measured host-to-device (``"h2d"``) or device-to-host (``"d2h"``) bandwidth of the first card, bytes per second: one 64 MB copy each way on first use, cached for the process;
    ``MLFRAME_FE_LINK_GBPS`` overrides both, and without a card (or on a failed probe) ``DEFAULT_LINK_BYTES_PER_S``."""
    raw = os.environ.get("MLFRAME_FE_LINK_GBPS", "").strip()
    if raw:
        try:
            return max(1e6, float(raw) * 1e9)
        except ValueError:
            logger.warning("MLFRAME_FE_LINK_GBPS=%r is not a number; measuring the link", raw)
    with _LINK_LOCK:  # one probe per process: a second thread waits for it instead of copying 64 MB again
        if direction not in _LINK:
            for key, value in _measure_link().items():
                _LINK.setdefault(key, value)
        return _LINK[direction]


def _measure_link() -> "dict[str, float]":
    """The bandwidth of both directions of the first card, bytes per second: measured with raw runtime copies of a scratch buffer, ``DEFAULT_LINK_BYTES_PER_S`` for what could not be measured."""
    out: "dict[str, float]" = {}
    try:
        import time

        import cupy as cp
        import numpy as np

        # raw runtime copies of a scratch buffer: the probe moves no data of the fit, so it stays out of the residency audits that hook the array-level copies
        nbytes = 32 << 20
        host = np.ones(nbytes, dtype=np.uint8)
        dev = cp.cuda.alloc(nbytes)
        rt = cp.cuda.runtime
        rt.memcpy(dev.ptr, host.ctypes.data, nbytes, rt.memcpyHostToDevice)
        t0 = time.perf_counter()
        rt.memcpy(dev.ptr, host.ctypes.data, nbytes, rt.memcpyHostToDevice)
        out["h2d"] = nbytes / max(1e-6, time.perf_counter() - t0)
        t0 = time.perf_counter()
        rt.memcpy(host.ctypes.data, dev.ptr, nbytes, rt.memcpyDeviceToHost)
        out["d2h"] = nbytes / max(1e-6, time.perf_counter() - t0)
        del dev
    except Exception as exc:  # no card or a failed copy: the assumed link
        logger.debug("planner: link bandwidth not measured (%r); assuming %.1f GB/s", exc, DEFAULT_LINK_BYTES_PER_S / 1e9)
    out.setdefault("h2d", DEFAULT_LINK_BYTES_PER_S)
    out.setdefault("d2h", DEFAULT_LINK_BYTES_PER_S)
    return out


def transfer_seconds(nbytes: float, residency_from: str, machine_to: str) -> float:
    """Seconds to bring ``nbytes`` living on ``residency_from`` (``"host"`` / ``"device"``) to a mode on ``machine_to`` (``"cpu"`` / ``"gpu{d}"``); zero when they are on the same side."""
    to_device = machine_to.startswith("gpu")
    if (residency_from == "device") == to_device:
        return 0.0
    return float(nbytes) / link_bytes_per_s("h2d" if to_device else "d2h")


def build_stage_model(
    specs: Sequence[StageSpec],
    facts: MachineFacts,
    *,
    rows: int,
    cols: int,
    vram_rows: int,
    seconds: "Callable[[StageSpec, str], tuple[float, str]]",
    scale: "Optional[Sequence[float]]" = None,
    ram_frames: "Optional[Callable[[StageSpec, str], float]]" = None,
    busy_share: "Optional[Callable[[StageSpec, str], Optional[float]]]" = None,
) -> StageModel:
    """The instance of the independent stages ``specs`` on ``facts``.

    ``seconds(spec, kind)`` gives a stage's wall on a machine of kind ``"gpu"`` or ``"cpu"`` and its source; a card runs it in ``wall * (most SMs / its SMs)``. ``scale`` multiplies the durations (the
    correction of a rolling re-plan). ``vram_rows`` are the decision rows. ``ram_frames(spec, kind)`` gives the frames of host RAM the stage holds on a machine of that kind (the measured peak
    the store keeps); without it every stage holds its ``spec.ram_frames``.

    ``busy_share(spec, kind)`` gives the share of a card's busy time the stage holds on a machine of that kind (measured; ``None`` when unmeasured, then it holds none). Every card has a resource
    ``busy{d}`` of capacity 1: a stage on a card holds its share there, and a stage on the host holds its share of the first card, which its families reach for whenever it has room (a stage
    planned on the host because the card looked full still launched there: at 100000 x 10000 two such cascades ran together, at 64 and 54 % of the card, and ran 110 and 61 s longer than one after
    the other)."""
    cells_bytes = float(max(1, rows)) * float(max(1, cols)) * 4.0
    capacity: "dict[str, float]" = {"cores": float(max(1, facts.cores)), "gil": 1.0, "ram": max(0.0, float(facts.ram_free))}
    for g in facts.gpus:
        capacity[f"vram{g.device_id}"] = float(max(0, int(g.free_bytes) - VRAM_CUSHION_BYTES))
        capacity[f"busy{g.device_id}"] = 1.0
    top_sms = max((max(1, g.sms) for g in facts.gpus), default=1)
    tasks = []
    sources: "dict[str, str]" = {}
    for i, spec in enumerate(specs):
        factor = float(scale[i]) if scale is not None else 1.0
        cores = max(1.0, min(capacity["cores"], float(math.floor(capacity["cores"] * spec.share + 1e-9))))

        def base_of(kind: str, spec: StageSpec = spec, cores: float = cores) -> "dict[str, float]":
            """The cores, interpreter-lock share and host RAM of the stage on a machine of ``kind``: a single stage always fits the RAM (it runs alone in the sequential order too), the demand decides
            what may overlap."""
            frames = float(ram_frames(spec, kind)) if ram_frames is not None else float(spec.ram_frames)
            ram = min(capacity["ram"], max(0.0, frames) * cells_bytes) if capacity["ram"] > 0 else 0.0
            return {"cores": cores, "gil": min(1.0, spec.share), "ram": ram}

        def busy_of(kind: str, device_id: int, spec: StageSpec = spec) -> "dict[str, float]":
            """The stage's share of card ``device_id`` on a machine of ``kind`` (empty when unmeasured)."""
            share = busy_share(spec, kind) if busy_share is not None else None
            return {f"busy{device_id}": min(1.0, float(share))} if share is not None and share > 0.0 else {}

        vram_need = max(float(MIN_STAGE_BYTES), float(spec.vram_mb) * float(1 << 20) * max(1.0, float(vram_rows) / VRAM_MEASURED_ROWS))
        modes: list[Mode] = []
        gpu_s = None
        in_bytes = float(spec.input_frames) * cells_bytes

        def moved(machine: str, src: str, in_bytes: float = in_bytes, residency: str = spec.input_residency) -> float:
            """The transfer of the stage's inputs to ``machine``: added only to an estimate the store did not measure in this placement (a measured wall already contains its copies)."""
            return 0.0 if src == "store" else transfer_seconds(in_bytes, residency, machine)

        if facts.gpus:
            gpu_s, src = seconds(spec, "gpu")
            sources[spec.name] = src
            modes.extend(
                Mode(f"gpu{g.device_id}", gpu_s * factor * top_sms / max(1, g.sms) + moved(f"gpu{g.device_id}", src), dict(base_of("gpu"), **{f"vram{g.device_id}": vram_need}, **busy_of("gpu", g.device_id)))
                for g in facts.gpus
                if vram_need <= capacity[f"vram{g.device_id}"]
            )
        if not modes:
            cpu_s, src = seconds(spec, "cpu")
            if gpu_s is not None and src == "reference":
                cpu_s = gpu_s * HOST_SLOWDOWN  # a card that cannot hold the stage: the host path, slower than the device estimate until measured
            sources[spec.name] = src
            modes.append(Mode("cpu", cpu_s * factor + moved("cpu", src), dict(base_of("cpu"), **(busy_of("cpu", facts.gpus[0].device_id) if facts.gpus else {}))))
        tasks.append(Task(spec.name, tuple(modes)))
    # the delay of an edge between machines: one frame of the fit crossing the link (the stages here are independent; a caller adding precedences gets the edge cost of their hand-off)
    machines = ["cpu"] + [f"gpu{g.device_id}" for g in facts.gpus]
    transfer = {(a, b): transfer_seconds(cells_bytes, "device" if a.startswith("gpu") else "host", b) for a in machines for b in machines if a != b and (a.startswith("gpu") != b.startswith("gpu"))}
    return StageModel(Instance(tuple(tasks), capacity, transfer), sources, facts)


def plan_waves(placements: "Sequence[Any]", names: Sequence[str]) -> "list[list[int]]":
    """The plan's placements as waves of stage indices: the stages planned to start together run together, the waves in the order of their starts; inside a wave the stage order."""
    index = {n: i for i, n in enumerate(names)}
    waves: "list[list[int]]" = []
    current_start: Optional[float] = None
    for p in sorted(placements, key=lambda p: (p.start, index[p.task])):
        if current_start is None or p.start > current_start + 1e-6:
            waves.append([])
            current_start = p.start
        waves[-1].append(index[p.task])
    return [sorted(w) for w in waves]


def device_of(machine: str) -> Optional[int]:
    """The card index of a machine name, ``None`` for the host."""
    return int(machine[3:]) if machine.startswith("gpu") else None


__all__ = ["GpuFacts", "MachineFacts", "StageModel", "StageSpec", "build_stage_model", "decision_rows", "device_of", "link_bytes_per_s", "plan_waves", "probe_machine", "transfer_seconds"]
