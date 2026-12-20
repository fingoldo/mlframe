"""The stage duration store: the realized walls of the FE stages on this machine, the planner's durations (section 2a, item 1 of the speed plan).

Every planned fit records the wall of each stage it ran (the three FE cascades, the hybrid variant lanes) with the frame's rows and columns. An entry keeps the exponential average of the wall per
cell (``wall / (rows * cols)``), so a stage measured at one size is estimated at another by the cell count, and a card that throttles or is shared is seen by the next plan. The store lives in the
process and is persisted as JSON in the host directory of the kernel tuning cache (``<KTC cache dir>/<hardware fingerprint>/mlframe_fe_stage_durations.json``): a new GPU, driver or CPU is a new
fingerprint and starts empty. Without pyutilz the store is in-process only.

The estimate of a stage is, in order: the store's entry; a time the KTC holds for it (``lookup("mlframe_fe_stage_wall", stage=..., kind=...)`` returning a region with ``seconds`` and optionally
``cells``; none are written today, the KTC holds backend choices, see PLAN-SPEED-26); the relative wall of ``STAGE_WEIGHTS`` (seconds at 100000 x 100) scaled by the cells.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any, Callable, Optional

import orjson

logger = logging.getLogger(__name__)

#: The weight of a new wall in the exponential average.
EMA_ALPHA = 0.3
#: The frame the reference walls (``STAGE_WEIGHTS``, ``_GROUP_WEIGHTS``) were measured on.
REFERENCE_CELLS = 100_000 * 100
FILE_NAME = "mlframe_fe_stage_durations.json"
KTC_KERNEL = "mlframe_fe_stage_wall"
_VERSION = 1


def _default_path() -> Optional[str]:
    """The JSON file in the KTC host directory of this machine, or ``None`` without pyutilz (the store is then in-process only)."""
    try:
        from pyutilz.performance.kernel_tuning.cache.cache_base import host_cache_dir

        return os.path.join(host_cache_dir(), FILE_NAME)
    except Exception as exc:  # no pyutilz or an unreadable fingerprint: the durations still work in-process
        logger.warning("stage durations: no KTC host directory (%r); the store is not persisted", exc)
        return None


class StageDurationStore:
    """Exponential averages of the realized wall per cell of every stage, by stage key and kind of machine (``"gpu"`` or ``"cpu"``)."""

    def __init__(self, path: Optional[str] = None, *, alpha: float = EMA_ALPHA, persist: bool = True) -> None:
        self.path = path
        self.alpha = float(alpha)
        self.persist = bool(persist) and path is not None
        self._lock = threading.Lock()
        self._entries: "dict[str, dict[str, float]]" = {}
        if self.persist:
            self._load()

    def __getstate__(self) -> "dict[str, Any]":
        """Everything but the lock (a live resource that cannot be pickled)."""
        return {k: v for k, v in self.__dict__.items() if k != "_lock"}

    def __setstate__(self, state: "dict[str, Any]") -> None:
        """Restore the saved fields with a fresh lock."""
        self.__dict__.update(state)
        self._lock = threading.Lock()

    @staticmethod
    def key(stage: str, kind: str) -> str:
        """The entry name of ``stage`` run on a machine of ``kind`` (the name a store written before the shape buckets holds its only entry under)."""
        return f"{stage}@{kind}"

    @staticmethod
    def bucket_key(stage: str, kind: str, rows: int, cols: int) -> str:
        """The entry name of ``stage`` on ``kind`` for frames of about ``rows x cols``: the two sizes rounded to a power of two. A wall per cell is not constant over shapes (a warm-up fit of 20000 x 30 costs
        4 times more per cell than 100000 x 100: fixed overheads), so an average that mixes shapes mis-plans both; each shape class keeps its own."""
        return f"{stage}@{kind}#{round(math.log2(max(1, int(rows))))}x{round(math.log2(max(1, int(cols))))}"

    def _load(self) -> None:
        """Read the persisted entries; a missing or corrupt file starts empty."""
        assert self.path is not None
        try:
            with open(self.path, "rb") as fh:
                data = orjson.loads(fh.read())
        except FileNotFoundError:
            return
        except Exception as exc:  # a corrupt file is replaced at the next save
            logger.warning("stage durations: %s unreadable (%r); starting empty", self.path, exc)
            return
        if isinstance(data, dict) and data.get("version") == _VERSION and isinstance(data.get("entries"), dict):
            self._entries = {str(k): dict(v) for k, v in data["entries"].items() if isinstance(v, dict) and float(v.get("rate", 0.0)) > 0.0}

    def _save(self) -> None:
        """Write the entries atomically (a temporary file renamed over the old one)."""
        if not self.persist or self.path is None:
            return
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tmp = f"{self.path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as fh:
                fh.write(orjson.dumps({"version": _VERSION, "entries": self._entries}, option=orjson.OPT_SORT_KEYS))
            os.replace(tmp, self.path)
        except Exception as exc:  # best-effort: the in-process entries stay valid for this fit
            logger.warning("stage durations: could not save %s (%r)", self.path, exc)

    def record(self, stage: str, kind: str, wall_s: float, rows: int, cols: int) -> None:
        """Fold one realized wall into the average of ``stage`` on ``kind`` and persist the store."""
        cells = float(max(1, int(rows))) * float(max(1, int(cols)))
        if not (wall_s > 0.0):
            return
        rate = float(wall_s) / cells
        with self._lock:
            k = self.bucket_key(stage, kind, rows, cols)
            e = self._entries.get(k)
            if e is None:
                e = {"rate": rate, "n": 0.0}
            else:
                e["rate"] = (1.0 - self.alpha) * float(e["rate"]) + self.alpha * rate
            e["n"] = float(e.get("n", 0.0)) + 1.0
            e.update(last_wall=float(wall_s), rows=float(rows), cols=float(cols))
            self._entries[k] = e
            self._save()

    def record_ram(self, stage: str, kind: str, frames: float, rows: int, cols: int, *, alone: bool) -> None:
        """Fold the measured host-memory peak of one run of ``stage`` on ``kind`` (``frames``: the drop of the free RAM from its start to its lowest point, in frames of ``rows x cols`` single
        values) into the entry the wall of that run went to.

        A run that had the host to itself raises the figure at once and lowers it by the average (a peak that grows is believed, a smaller one only slowly); a run beside other stages sees their
        memory too, and their frees, so it only seeds a stage that has no figure yet, and the first run alone replaces that seed whatever its size (the seed measured the other stages)."""
        self._record_figure("ram_frames", stage, kind, frames, rows, cols, alone=alone)

    def ram_frames(self, stage: str, kind: str, rows: int, cols: int) -> Optional[float]:
        """The measured host-memory peak of ``stage`` on ``kind`` in frames of ``rows x cols`` single values (the entry of the shape class, else the nearest one), or ``None`` when none was measured."""
        return self._figure("ram_frames", stage, kind, rows, cols)

    def record_busy(self, stage: str, kind: str, share: float, rows: int, cols: int, *, alone: bool) -> None:
        """Fold the measured busy share of the card in one run of ``stage`` on ``kind`` (the mean, over the run, of the card's busy fraction) into the entry the wall of that run went to.

        The rule of :meth:`record_ram`: a run alone sets the figure (a larger share at once, a smaller one by the average); a run beside other stages reads their kernels too, so it only seeds a
        stage without a figure. That seed over-states the share, so the next plan runs the stage apart and measures it alone, and that measurement replaces the seed: averaged into it, the
        seeds of 0.49 to 0.62 measured beside other stages at 100000 x 10000 would have kept the five hybrid stages (0.12 to 0.73 alone) one after another for several more fits."""
        self._record_figure("busy", stage, kind, min(1.0, share), rows, cols, alone=alone)

    def busy_share(self, stage: str, kind: str, rows: int, cols: int) -> Optional[float]:
        """The measured busy share of the card in a run of ``stage`` on ``kind`` (the entry of the shape class, else the nearest one), or ``None`` when none was measured."""
        return self._figure("busy", stage, kind, rows, cols)

    def _record_figure(self, field: str, stage: str, kind: str, value: float, rows: int, cols: int, *, alone: bool) -> None:
        """Fold a measured ``value`` of ``field`` into the entry of the run's wall (see :meth:`record_ram`)."""
        if not (value >= 0.0) or math.isinf(value):
            return
        with self._lock:
            e = self._entries.get(self.bucket_key(stage, kind, rows, cols))
            if e is None:
                return  # the wall of the run is recorded first; without it there is no entry to hold the figure
            old = e.get(field)
            measured_alone = f"{field}_alone"  # 1.0 once a run alone set the figure; a seed of a shared run (or of an older store) has 0.0 or nothing
            if old is None or (alone and not e.get(measured_alone)):
                e[field] = float(value)
            elif alone:
                e[field] = float(value) if value > float(old) else (1.0 - self.alpha) * float(old) + self.alpha * float(value)
            else:
                return
            e[measured_alone] = 1.0 if alone else float(e.get(measured_alone, 0.0))
            self._save()

    def _figure(self, field: str, stage: str, kind: str, rows: int, cols: int) -> Optional[float]:
        """The measured ``field`` of ``stage`` on ``kind`` (the entry of the shape class, else the nearest one that holds it), else the largest figure the stage has on another kind of
        machine, else ``None``.

        A stage runs the same families whatever machine the plan named (a stage planned on the host still launches on the card when it finds room), so its figure on another kind is a
        far better guess than the prior. Without it a fit whose stages moved from the host to the card (more room counted on the card) planned 0.8 frames, 2.98 GB, for each stage at
        100000 x 10000, ran the three cascades one after another and was stopped by the low-memory guard at 660 s, past the 660 s the whole run had taken before. The largest figure
        errs on the safe side, and the first run on the new kind measures its own."""
        with self._lock:
            own = self._figure_locked(field, stage, kind, rows, cols)
            if own is not None:
                return own
            prefix = f"{stage}@"
            kinds = sorted({name[len(prefix) :].split("#", 1)[0] for name in self._entries if name.startswith(prefix)} - {kind})
            others = [f for f in (self._figure_locked(field, stage, k, rows, cols) for k in kinds) if f is not None]
        return max(others) if others else None

    def _figure_locked(self, field: str, stage: str, kind: str, rows: int, cols: int) -> Optional[float]:
        """The measured ``field`` of ``stage`` on exactly ``kind``: the entry of the shape class, else the nearest one that holds it, else ``None``. The caller holds the lock."""
        e = self._entries.get(self.bucket_key(stage, kind, rows, cols))
        if e is None or field not in e:
            e = self._nearest_locked(stage, kind, rows, cols)
        if e is None or field not in e:
            return None
        return float(e[field])

    def estimate(self, stage: str, kind: str, rows: int, cols: int) -> Optional[float]:
        """The average wall per cell of ``stage`` on ``kind`` times the cells of ``rows x cols``, or ``None`` when nothing was recorded."""
        with self._lock:
            e = self._entries.get(self.bucket_key(stage, kind, rows, cols))
            if e is None:
                e = self._nearest_locked(stage, kind, rows, cols)
        if e is None:
            return None
        return float(e["rate"]) * float(max(1, int(rows))) * float(max(1, int(cols)))

    def _nearest_locked(self, stage: str, kind: str, rows: int, cols: int) -> "Optional[dict[str, float]]":
        """The entry of the shape class nearest to ``rows x cols`` (in powers of two) for ``stage`` on ``kind``, else the unbucketed entry of an older store, else ``None``. The caller holds the lock."""
        prefix = f"{self.key(stage, kind)}#"
        want = (math.log2(max(1, int(rows))), math.log2(max(1, int(cols))))
        best, best_distance = None, float("inf")
        for name, entry in self._entries.items():
            if not name.startswith(prefix):
                continue
            try:
                r, c = name[len(prefix) :].split("x")
                distance = abs(float(r) - want[0]) + abs(float(c) - want[1])
            except ValueError:
                continue
            if distance < best_distance:
                best, best_distance = entry, distance
        return best if best is not None else self._entries.get(self.key(stage, kind))

    def entries(self) -> "dict[str, dict[str, float]]":
        """A copy of the entries."""
        with self._lock:
            return {k: dict(v) for k, v in self._entries.items()}


_STORE: Optional[StageDurationStore] = None
_STORE_LOCK = threading.Lock()


def get_store() -> StageDurationStore:
    """The process store, persisted under the KTC host directory when pyutilz is installed."""
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = StageDurationStore(_default_path())
        return _STORE


def set_store(store: Optional[StageDurationStore]) -> None:
    """Replace the process store (tests; ``None`` makes the next :func:`get_store` build it again)."""
    global _STORE
    with _STORE_LOCK:
        _STORE = store


def ktc_prior(stage: str, kind: str, rows: int, cols: int, cache_getter: "Optional[Callable[[], Any]]" = None) -> Optional[float]:
    """A wall the kernel tuning cache holds for ``stage`` on ``kind`` (lookup only, never a sweep), scaled to ``rows x cols`` by its ``cells``; ``None`` when it holds none."""
    try:
        if cache_getter is None:
            from .._kernel_tuning import get_kernel_tuning_cache

            cache_getter = get_kernel_tuning_cache
        cache = cache_getter()
        if cache is None:
            return None
        region = cache.lookup(KTC_KERNEL, stage=stage, kind=kind)
    except Exception as exc:  # a KTC without the entry or unreadable: no prior
        logger.warning("stage durations: the KTC lookup for %s failed (%r); the stage has no prior", stage, exc)
        return None
    if not isinstance(region, dict):
        return None
    seconds = region.get("seconds")
    if not isinstance(seconds, (int, float)) or seconds <= 0:
        return None
    cells = region.get("cells")
    if isinstance(cells, (int, float)) and cells > 0:
        return float(seconds) * float(max(1, int(rows))) * float(max(1, int(cols))) / float(cells)
    return float(seconds)


def stage_seconds(
    stage: str, kind: str, rows: int, cols: int, reference_s: float, *, store: Optional[StageDurationStore] = None, cache_getter: "Optional[Callable[[], Any]]" = None
) -> "tuple[float, str]":
    """The planned wall of ``stage`` on ``kind`` and its source (``"store"``, ``"ktc"`` or ``"reference"``)."""
    s = store if store is not None else get_store()
    got = s.estimate(stage, kind, rows, cols)
    if got is not None and got > 0.0:
        return got, "store"
    prior = ktc_prior(stage, kind, rows, cols, cache_getter)
    if prior is not None:
        return prior, "ktc"
    return float(reference_s) * float(max(1, int(rows))) * float(max(1, int(cols))) / REFERENCE_CELLS, "reference"


#: The measured peak is sampled every ``RAM_SAMPLE_S`` seconds (``_fe_stage_ram_watch``): a spike between two samples is missed, so the plan holds this much more than the measured figure.
RAM_MARGIN = 1.25


def stage_ram_frames(stage: str, kind: str, rows: int, cols: int, prior_frames: float, *, store: Optional[StageDurationStore] = None) -> "tuple[float, str]":
    """The frames of host RAM ``stage`` on ``kind`` is planned to hold and their source: the measured peak with ``RAM_MARGIN`` (``"store"``), else ``prior_frames`` (``"prior"``)."""
    s = store if store is not None else get_store()
    got = s.ram_frames(stage, kind, rows, cols)
    if got is not None:
        return got * RAM_MARGIN, "store"
    return float(prior_frames), "prior"


__all__ = ["RAM_MARGIN", "StageDurationStore", "get_store", "ktc_prior", "set_store", "stage_ram_frames", "stage_seconds"]
