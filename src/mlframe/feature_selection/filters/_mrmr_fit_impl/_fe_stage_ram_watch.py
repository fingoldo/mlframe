"""The host-memory peak and the card's busy share of every planned FE stage, measured while the stages run, for the stage store (``StageDurationStore.record_ram`` and ``record_busy``).

The busy share is the mean, over the stage's run, of the busiest card's busy fraction (NVML's utilization, read with the free RAM). A stage planned on the host still launches on the card when
its families find room there, so the share is measured whatever the plan said.

A stage's figure is the drop of the free host RAM (the smaller of free physical memory and free commit, ``host_memory``) from its start to the lowest free figure seen while it ran. The free RAM is read
every ``RAM_SAMPLE_S`` seconds by one thread for the whole planned run, and at every start and end. The planner used to hold 0.8 frames of the whole fit for every stage: at 100000 x 10000 that was
3.2 GB a stage against about 5 GB free, so the five hybrid variant lanes ran one after another (held 53 to 143 s each at the dispatcher) whatever they really held.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)

#: Seconds between two reads of the free host RAM (``GlobalMemoryStatusEx`` takes about 3 us on Windows).
RAM_SAMPLE_S = 0.1


def _free_bytes() -> Optional[float]:
    """The free host RAM in bytes, or ``None`` when it cannot be read."""
    try:
        from mlframe.system import host_memory

        return float(host_memory()[0])
    except Exception as exc:  # best-effort: an unreadable figure leaves the stage unmeasured, the plan keeps its prior
        logger.debug("stage RAM watch: free RAM unreadable (%r)", exc)
        return None


_NVML: "list[object]" = []  # [module, handles] once NVML answered; [None] when it cannot (no NVIDIA driver, no pynvml)
_NVML_LOCK = threading.Lock()


def _busy_fraction() -> Optional[float]:
    """The busiest card's busy fraction now (0 .. 1), or ``None`` without NVML."""
    with _NVML_LOCK:
        if not _NVML:
            try:
                import pynvml

                pynvml.nvmlInit()
                _NVML.extend([pynvml, [pynvml.nvmlDeviceGetHandleByIndex(d) for d in range(pynvml.nvmlDeviceGetCount())]])
            except Exception as exc:  # best-effort: without NVML the stages are not measured and the plan holds no busy share
                logger.debug("stage watch: NVML unavailable (%r)", exc)
                _NVML.append(None)
        nv = _NVML[0]
    if nv is None:
        return None
    try:
        handles = _NVML[1]
        return max((float(nv.nvmlDeviceGetUtilizationRates(h).gpu) / 100.0 for h in handles), default=None)  # type: ignore[attr-defined]
    except Exception as exc:  # best-effort: an unreadable sample is skipped
        logger.debug("stage watch: busy fraction unreadable (%r)", exc)
        return None


class StageRamWatch:
    """Per-stage peaks of host-memory use and busy shares of the card: ``start(i)`` and ``stop(i)`` around stage ``i``; ``peak_bytes(i)``, ``busy_share(i)`` and ``alone(i)`` after it
    stopped."""

    def __init__(self, sample_s: float = RAM_SAMPLE_S) -> None:
        self._sample_s = float(sample_s)
        self._lock = threading.Lock()
        self._start: "dict[int, float]" = {}
        self._low: "dict[int, float]" = {}
        self._active: "set[int]" = set()
        self._shared: "set[int]" = set()
        self._done: "dict[int, float]" = {}
        self._busy_sum: "dict[int, float]" = {}
        self._busy_n: "dict[int, int]" = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def __getstate__(self) -> "dict[str, object]":
        """The measured figures without the lock, the stop event and the thread (live resources that cannot be pickled)."""
        return {k: v for k, v in self.__dict__.items() if k not in ("_lock", "_stop", "_thread")}

    def __setstate__(self, state: "dict[str, object]") -> None:
        """Restore the figures with a fresh lock and stop event and no thread."""
        self.__dict__.update(state)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self) -> "StageRamWatch":
        self._thread = threading.Thread(target=self._run, name="fe-stage-ram-watch", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _observe(self, free: Optional[float], busy: Optional[float] = None) -> None:
        """Lower the free-RAM minimum of every running stage to ``free`` and add the busy fraction ``busy`` to their sums. The caller holds the lock."""
        for i in self._active:
            if free is not None and free < self._low[i]:
                self._low[i] = free
            if busy is not None:
                self._busy_sum[i] = self._busy_sum.get(i, 0.0) + busy
                self._busy_n[i] = self._busy_n.get(i, 0) + 1

    def _run(self) -> None:
        """Read the free RAM every ``sample_s`` seconds until the watch closes."""
        while not self._stop.wait(self._sample_s):
            with self._lock:
                if not self._active:
                    continue
            free = _free_bytes()
            busy = _busy_fraction()
            with self._lock:
                self._observe(free, busy)

    def start(self, i: int) -> None:
        """Stage ``i`` starts: its baseline is the free RAM now."""
        free = _free_bytes()
        with self._lock:
            self._observe(free)
            if free is None:
                return
            if self._active:
                self._shared.add(i)
                self._shared.update(self._active)
            self._start[i] = free
            self._low[i] = free
            self._active.add(i)

    def stop(self, i: int) -> None:
        """Stage ``i`` ends: its peak is its baseline less the lowest free RAM seen while it ran."""
        free = _free_bytes()
        with self._lock:
            self._observe(free)
            if i not in self._active:
                return
            self._active.discard(i)
            self._done[i] = max(0.0, self._start[i] - self._low[i])

    def peak_bytes(self, i: int) -> Optional[float]:
        """The measured peak of stage ``i`` in bytes, ``None`` when it was not measured."""
        with self._lock:
            return self._done.get(i)

    def busy_share(self, i: int) -> Optional[float]:
        """The mean busy fraction of the card while stage ``i`` ran, ``None`` when no sample fell in its run (NVML absent, or a stage shorter than one sample)."""
        with self._lock:
            n = self._busy_n.get(i, 0)
            return self._busy_sum[i] / n if n else None

    def alone(self, i: int) -> bool:
        """Whether stage ``i`` ran with no other watched stage beside it (its figure is then its own)."""
        with self._lock:
            return i not in self._shared


__all__ = ["RAM_SAMPLE_S", "StageRamWatch"]
