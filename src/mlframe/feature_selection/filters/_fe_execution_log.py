"""Execution log of an MRMR fit: which stage ran when, on which thread and device, with what memory around it, and which backend the kernels inside it chose.

One record per timed interval (every ``fe_family_timer`` / ``fe_timed`` stage and every gate lap of the FE families), written when the interval ends:

* ``seq``, ``parent`` and ``depth``: the order of the starts and the enclosing interval of the same thread (the stage tree);
* ``t_start`` / ``t_end`` (epoch seconds) and ``wall_s``: the moments the stage began and ended, on the clock of the hardware timeline and of ``MLFRAME_STAGE_LEDGER``;
* ``thread`` and ``thread_name``, ``cuda_device`` (the current device of the thread, ``None`` without cupy) and ``inflight`` (how many other intervals were open when this one began: the concurrency it ran in);
* ``vram_free_mb_start`` / ``_end``, ``pool_used_mb_start`` / ``_end`` (the cupy pool of the current device) and ``rss_mb_start`` / ``_end``: what the stage left behind;
* ``info``: what the stage and its kernels report through :func:`annotate` (row and column counts, residency of the inputs and outputs, the kernel variant that ran) and ``ktc``, the list of ``{label, work, device}``
  of every kernel-tuning decision taken inside the stage (the central chooser reports them).

On by default (a few microseconds per interval; one list of at most ``MAX_EVENTS`` records per process); ``MLFRAME_EXEC_LOG=0`` switches it off. A fit stores its own slice as ``fe_execution_log_`` and
``MRMR.get_fe_execution_log()`` returns it as a frame.
"""

from __future__ import annotations

import collections
import logging
import os
import sys
import threading
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

ENV = "MLFRAME_EXEC_LOG"
MAX_EVENTS = 200_000

_LOCK = threading.Lock()
_EVENTS: "collections.deque[dict[str, Any]]" = collections.deque(maxlen=MAX_EVENTS)
_TLS = threading.local()
_SEQ = 0
_OPEN = 0
_PROCESS: Any = None
_EPOCH_OFFSET = time.time() - time.perf_counter()  # epoch seconds = this + perf_counter(): a monotonic reading on the epoch clock, with no call of ``time.time`` per record


def _now() -> float:
    """The current time in epoch seconds from the monotonic clock."""
    return _EPOCH_OFFSET + time.perf_counter()


def enabled() -> bool:
    """Whether the execution log records (default yes; ``MLFRAME_EXEC_LOG=0|false|off|no`` switches it off)."""
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def _stack() -> "list[dict[str, Any]]":
    """The open intervals of the calling thread, outermost first."""
    stack = getattr(_TLS, "stack", None)
    if stack is None:
        stack = _TLS.stack = []
    return stack


def _rss_mb() -> float:
    """Resident memory of the process in MB (``nan`` without psutil)."""
    global _PROCESS
    try:
        if _PROCESS is None:
            import psutil

            _PROCESS = psutil.Process()
        return float(_PROCESS.memory_info().rss) / 2**20
    except Exception as exc:  # best-effort: psutil missing or the process handle failed; the log then carries nan, the fit is unaffected
        logger.debug("execution log: resident memory unreadable (%s: %s)", type(exc).__name__, exc)
        return float("nan")


def _gpu_state() -> "tuple[Optional[int], float, float]":
    """``(current device id, free VRAM in MB, pool bytes in use in MB)`` of the calling thread; ``(None, nan, nan)`` when cupy was never imported or no device answers. Never imports cupy."""
    cp = sys.modules.get("cupy")
    if cp is None:
        return None, float("nan"), float("nan")
    try:
        device = int(cp.cuda.runtime.getDevice())
        free = float(cp.cuda.runtime.memGetInfo()[0]) / 2**20
        pool = float(cp.get_default_memory_pool().used_bytes()) / 2**20
        return device, free, pool
    except Exception as exc:  # best-effort: no usable device in this thread; the log then carries nan, the fit is unaffected
        logger.debug("execution log: no device state in this thread (%s: %s)", type(exc).__name__, exc)
        return None, float("nan"), float("nan")


def begin(name: str, *, device: Optional[str] = None, in_gb: Optional[float] = None) -> "Optional[dict[str, Any]]":
    """Open an interval named ``name`` on the calling thread; returns its record (to hand to :func:`end`) or ``None`` when the log is off."""
    global _SEQ, _OPEN
    if not enabled():
        return None
    cuda_device, free_mb, pool_mb = _gpu_state()
    stack = _stack()
    with _LOCK:
        _SEQ += 1
        seq = _SEQ
        inflight = _OPEN
        _OPEN += 1
    event: "dict[str, Any]" = {
        "seq": seq,
        "name": str(name),
        "parent": stack[-1]["name"] if stack else None,
        "depth": len(stack),
        "thread": threading.get_ident(),
        "thread_name": threading.current_thread().name,
        "cuda_device": cuda_device,
        "labelled_device": device,
        "in_gb": in_gb,
        "inflight": inflight,
        "vram_free_mb_start": free_mb,
        "pool_used_mb_start": pool_mb,
        "rss_mb_start": _rss_mb(),
        "t_start": _now(),
        "info": {},
        "ktc": [],
    }
    stack.append(event)
    return event


def end(event: "Optional[dict[str, Any]]") -> None:
    """Close the interval opened by :func:`begin` and append its record."""
    global _OPEN
    if event is None:
        return
    event["t_end"] = _now()
    event["wall_s"] = event["t_end"] - event["t_start"]
    _, free_mb, pool_mb = _gpu_state()
    event["vram_free_mb_end"] = free_mb
    event["pool_used_mb_end"] = pool_mb
    event["rss_mb_end"] = _rss_mb()
    stack = _stack()
    if event in stack:
        stack.remove(event)
    with _LOCK:
        _OPEN -= 1
        _EVENTS.append(event)


def count(**amounts: float) -> None:
    """Add ``amounts`` to the counters of the innermost open interval of the calling thread (``info[key] += amount``): blocks run on the device or on the host, candidates scored, copies made."""
    stack = getattr(_TLS, "stack", None)
    if stack:
        info = stack[-1]["info"]
        for key, amount in amounts.items():
            info[key] = info.get(key, 0) + amount


def record_interval(name: str, wall_s: float) -> None:
    """Append a record for an interval that has just ended and was timed by the caller (``record_fe_family_wall``): no memory readings, ``t_start`` is ``wall_s`` before now."""
    global _SEQ
    if not enabled():
        return
    now = _now()
    stack = _stack()
    with _LOCK:
        _SEQ += 1
        seq = _SEQ
    event: "dict[str, Any]" = {
        "seq": seq, "name": str(name), "parent": stack[-1]["name"] if stack else None, "depth": len(stack), "thread": threading.get_ident(), "thread_name": threading.current_thread().name,
        "t_start": now - float(wall_s), "t_end": now, "wall_s": float(wall_s), "info": {}, "ktc": [],
    }
    with _LOCK:
        _EVENTS.append(event)


def annotate(**fields: Any) -> None:
    """Attach ``fields`` to the innermost open interval of the calling thread (a no-op outside any interval or with the log off): row and column counts, residency, the kernel variant."""
    stack = getattr(_TLS, "stack", None)
    if stack:
        stack[-1]["info"].update(fields)


def note_ktc(label: str, work: Any, device: bool, data_in: "str | None" = None, data_out: "str | None" = None) -> None:
    """Record a kernel-tuning decision (kernel ``label``, ``work``, the device chosen or not, and the residency of its input and output the decision was asked for when known) on the innermost
    open interval of the calling thread."""
    stack = getattr(_TLS, "stack", None)
    if stack:
        entry: "dict[str, Any]" = {"label": str(label), "work": work, "device": bool(device)}
        if data_in is not None:
            entry["data_in"] = data_in
        if data_out is not None:
            entry["data_out"] = data_out
        stack[-1]["ktc"].append(entry)


def open_names() -> "list[str]":
    """The names of the intervals open on the calling thread, outermost first (empty on a thread with none, e.g. a worker of a stage)."""
    stack = getattr(_TLS, "stack", None)
    return [str(e.get("name", "")) for e in stack] if stack else []


def mark() -> int:
    """A position in the log: pass it to :func:`since` at the end of a fit to get the records of that fit."""
    with _LOCK:
        return int(_SEQ)


def since(position: int) -> "list[dict[str, Any]]":
    """The records of the intervals that began after ``position`` (a :func:`mark`), in the order they began; copies, safe to keep."""
    with _LOCK:
        events = [e for e in _EVENTS if e["seq"] > position]
    events.sort(key=lambda e: e["seq"])
    return [{**e, "info": dict(e["info"]), "ktc": list(e["ktc"])} for e in events]


def store_execution_log(estimator: Any) -> None:
    """Store the records of the fit that is ending on ``estimator.fe_execution_log_`` (empty when the log is off or the fit never marked its start)."""
    position = getattr(estimator, "_exec_log_mark", None)
    estimator.fe_execution_log_ = since(int(position)) if (position is not None and enabled()) else []


def execution_log_frame(estimator: Any) -> Any:
    """``fe_execution_log_`` of a fitted estimator as a frame (see :func:`frame`); an empty frame for an unfitted one or with the log off."""
    return frame(list(getattr(estimator, "fe_execution_log_", None) or []))


def reset() -> None:
    """Forget every record (tests)."""
    global _SEQ, _OPEN
    with _LOCK:
        _EVENTS.clear()
        _SEQ = 0
        _OPEN = 0
    _TLS.stack = []


def frame(events: "list[dict[str, Any]]") -> Any:
    """The records as a pandas frame in start order; the ``info`` dict becomes ``info.<key>`` columns and the number of kernel-tuning decisions ``n_ktc`` (the list stays in ``ktc``)."""
    import pandas as pd

    rows = []
    for e in events:
        row = {k: v for k, v in e.items() if k != "info"}
        row["n_ktc"] = len(e.get("ktc") or [])
        row.update({f"info.{k}": v for k, v in (e.get("info") or {}).items()})
        rows.append(row)
    return pd.DataFrame(rows)
