"""Fit-scoped policy for Python's cyclic garbage collector.

A wide MRMR fit allocates hundreds of thousands of long-lived container objects (pair dicts, rejection records, kernel caches) on top
of a heap of a few million objects that the imports and the caller left. The generational collector rescans that old heap at every
full collection while holding the interpreter lock: a warm 100000 x 1000 fit spent 4.25 s in collections (3.2 s of it in 22 full
ones that freed about 220 objects), time in which no other fit thread runs host work.

``enter_fit_gc_scope`` runs on the first concurrent fit: it freezes the heap that exists at that moment (``gc.freeze``: those objects
move to the permanent generation and are no longer scanned) and raises the generation-0 threshold, so young objects are inspected in
larger, rarer batches. ``exit_fit_gc_scope`` undoes both when the last concurrent fit ends, so the caller's cycles are collected
again afterwards. Objects created during the fit are still collected. Measured on the same fit: 1.2 s in collections instead of 4.2 s,
same selection.

Left alone: a process whose collector is disabled, and one that froze its own heap before the fit (a pre-fork server), since
``gc.unfreeze`` would hand that heap back to the collector. ``MLFRAME_FIT_GC_FREEZE=0`` turns the policy off.
"""

from __future__ import annotations

import gc
import threading

from mlframe.utils.env_flags import env_flag

# gen0 threshold during a fit; the default is 700, which triggered about 5800 gen0 and 520 gen1 collections in the 100000 x 1000 fit
FIT_GEN0_THRESHOLD = 50000

_LOCK = threading.Lock()
_DEPTH = 0
_FROZE = False
_SAVED_THRESHOLD: tuple[int, int, int] | None = None
_SET_THRESHOLD: tuple[int, int, int] | None = None


def enter_fit_gc_scope() -> None:
    """Freeze the pre-fit heap and raise the gen0 threshold on the first concurrent fit."""
    global _DEPTH, _FROZE, _SAVED_THRESHOLD, _SET_THRESHOLD
    with _LOCK:
        _DEPTH += 1
        if _DEPTH != 1 or not gc.isenabled() or not env_flag("MLFRAME_FIT_GC_FREEZE", True):
            return
        if gc.get_freeze_count() == 0:
            gc.freeze()
            _FROZE = True
        t0, t1, t2 = gc.get_threshold()
        if 0 < t0 < FIT_GEN0_THRESHOLD:
            _SAVED_THRESHOLD = (t0, t1, t2)
            _SET_THRESHOLD = (FIT_GEN0_THRESHOLD, t1, t2)
            gc.set_threshold(*_SET_THRESHOLD)


def exit_fit_gc_scope() -> None:
    """Undo ``enter_fit_gc_scope`` when the last concurrent fit ends; a threshold the caller changed during the fit is kept."""
    global _DEPTH, _FROZE, _SAVED_THRESHOLD, _SET_THRESHOLD
    with _LOCK:
        _DEPTH = max(0, _DEPTH - 1)
        if _DEPTH:
            return
        if _FROZE:
            gc.unfreeze()
            _FROZE = False
        if _SAVED_THRESHOLD is not None and gc.get_threshold() == _SET_THRESHOLD:
            gc.set_threshold(*_SAVED_THRESHOLD)
        _SAVED_THRESHOLD = _SET_THRESHOLD = None
