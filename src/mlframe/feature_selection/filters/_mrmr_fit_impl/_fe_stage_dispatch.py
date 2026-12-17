"""The dispatcher that replaces the wave barrier of the planned FE stages.

The plan (``filters/_fe_plan``) places every stage on a machine at a start time with the cumulative resources (cores, interpreter lock, host memory, the memory of a card) its mode holds. The earlier runtime cut the
placements into waves of equal start and ran the waves one after the other, so a stage planned for the second wave waited for the slowest stage of the first even when the resources it needs were free long before.
Here every stage is a worker that asks the dispatcher to enter: stages enter in the order of their planned starts, each as soon as its demand fits next to the stages that run, whatever wave the plan put it in. The
machine of a stage is the plan's; only the moment of the start follows the realized walls, so the plan's resource limits hold at every instant.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

#: Capacities are compared to this tolerance, as the plan's own validity check does.
_EPS = 1e-6


class StageDispatcher:
    """Admits the stages ``0 .. n-1`` in the order ``order``, each when its ``demand`` (resource -> amount) fits the ``capacity`` left by the stages that were admitted and have not left.

    A stage that does not fit even alone is admitted as soon as nothing runs (no deadlock: the plan checked every mode against the capacities)."""

    def __init__(self, order: Sequence[int], demands: Sequence[Mapping[str, float]], capacity: Mapping[str, float]) -> None:
        self._order = list(order)
        self._demands = [dict(d) for d in demands]
        self._capacity = {k: float(v) for k, v in capacity.items()}
        self._used: "dict[str, float]" = {}
        self._next = 0
        self._running = 0
        self._cond = threading.Condition()
        self.admitted: "list[int]" = []
        self.waited: "dict[int, tuple[float, str]]" = {}  # stage -> (seconds blocked in ``enter``, what blocked it first: "order" or the resource names)

    def __getstate__(self) -> "dict[str, Any]":
        """Everything but the condition (a live resource that cannot be pickled)."""
        return {k: v for k, v in self.__dict__.items() if k != "_cond"}

    def __setstate__(self, state: "dict[str, Any]") -> None:
        """Restore the saved fields with a fresh condition."""
        self.__dict__.update(state)
        self._cond = threading.Condition()

    def _fits(self, i: int) -> bool:
        """Whether stage ``i`` fits next to the running stages."""
        if self._running == 0:
            return True
        return all(self._used.get(r, 0.0) + float(a) <= self._capacity.get(r, 0.0) + _EPS for r, a in self._demands[i].items())

    def enter(self, i: int) -> None:
        """Block until stage ``i`` is next in the order and fits, then take its demand."""
        with self._cond:
            t0 = time.perf_counter()
            # seconds spent behind each reason; the report names the one that held the stage longest (a stage first behind the order for an instant and then behind the
            # interpreter lock for 15 s was reported as held by the order)
            held: "dict[str, float]" = {}
            why, since = "", t0
            while not (self._order[self._next] == i and self._fits(i)):
                now_why = "order" if self._order[self._next] != i else ",".join(r for r, a in self._demands[i].items() if self._used.get(r, 0.0) + float(a) > self._capacity.get(r, 0.0) + _EPS)
                now = time.perf_counter()
                if why:
                    held[why] = held.get(why, 0.0) + (now - since)
                why, since = now_why, now
                self._cond.wait(timeout=1.0)
            if why:
                held[why] = held.get(why, 0.0) + (time.perf_counter() - since)
                self.waited[i] = (time.perf_counter() - t0, max(held, key=lambda k: held[k]))
            for r, a in self._demands[i].items():
                self._used[r] = self._used.get(r, 0.0) + float(a)
            self._running += 1
            self._next += 1
            self.admitted.append(i)
            self._cond.notify_all()

    def leave(self, i: int) -> None:
        """Release the demand of stage ``i`` (also after a failure) and wake the waiting stages."""
        with self._cond:
            for r, a in self._demands[i].items():
                self._used[r] = self._used.get(r, 0.0) - float(a)
            self._running -= 1
            self._cond.notify_all()


def concurrent_scale(demands: Sequence[Mapping[str, float]], capacity: Mapping[str, float], resource: str, max_stages: int = 14) -> float:
    """How far the ``resource`` demands can be scaled up with every set of stages the dispatcher can run together still within the capacity of the resource: ``capacity / (largest total demand of such a set)``, at least 1.

    A set runs together when its summed demands fit the capacities of every resource (the dispatcher's own rule; a stage that fits nowhere alone runs alone). Budgets of the device memory split among all
    the stages of a group, instead of the stages that can overlap, left each stage a third of the memory it may use."""
    n = len(demands)
    cap = float(capacity.get(resource, 0.0))
    if n == 0 or n > max_stages or cap <= 0.0:
        return 1.0
    best = max((float(d.get(resource, 0.0)) for d in demands), default=0.0)
    for mask in range(1, 1 << n):
        members = [i for i in range(n) if mask >> i & 1]
        used: "dict[str, float]" = {}
        for i in members:
            for r, a in demands[i].items():
                used[r] = used.get(r, 0.0) + float(a)
        if all(used.get(r, 0.0) <= float(capacity.get(r, 0.0)) + _EPS for r in used):
            best = max(best, used.get(resource, 0.0))
    return max(1.0, cap / best) if best > 0.0 else 1.0


__all__ = ["StageDispatcher", "concurrent_scale"]
