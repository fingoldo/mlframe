"""Fit-level data residency: where each stage of an MRMR fit runs, and so where its data and results live.

The decision is the planner's, not a size rule: at the start of a fit the stage chain of the fit (``_fe_plan._fit_chain``) is placed on this machine's host and cards with the durations the stage store has
measured here (the reference walls, the host slower, until it has), the transfers between sides and the free VRAM of every card. A machine where one card holds the working set and is faster gets every stage
on that card: ``resident``, and no stage keeps its data in host RAM. A weak or small card, several cards or a strong host get another plan, stage by stage.

Under the plan, a kernel decision that names no placement is asked for the scenario of the stage it runs in: device-in / device-out in a stage planned on a card (its data is there and its result stays there),
the host default in a stage planned on the host (:func:`default_placement`). The record of the plan is the estimator's ``fit_residency_``; the realized walls of the stages go back to the store at the end of the
fit (:func:`record_realized`).

``MLFRAME_FIT_RESIDENT=0`` keeps every fit host-planned, ``=1`` forces the card plan whenever a GPU is usable.
"""

from __future__ import annotations

import logging
import os
import threading

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

#: the decision of the running fit: module-wide, so the worker threads of the fit's stages read it too (one fit at a time per process is the supported case)
_STATE: dict = {"record": None}
_LOCK = threading.Lock()


def _mode() -> "str | None":
    """``"0"`` / ``"1"`` when ``MLFRAME_FIT_RESIDENT`` forces a side, else ``None``."""
    raw = os.environ.get("MLFRAME_FIT_RESIDENT", "").strip()
    return raw if raw in ("0", "1") else None


def decide_fit_residency(n_rows: int, n_cols: int) -> dict:
    """Plan the fit's stage chain and record it (for the fit running in this process); returns the record: ``resident``, ``reason``, ``machines`` (stage -> machine), ``makespan``, ``status``, ``sources`` and
    ``durations`` of the plan."""
    record: dict = {"resident": False, "reason": "", "machines": {}, "rows": int(n_rows), "cols": int(n_cols)}
    forced = _mode()
    try:
        from ._gpu_policy import gpu_globally_disabled

        usable = not gpu_globally_disabled()
        if usable:
            from ._fe_gpu_strict import _cuda_usable

            usable = bool(_cuda_usable())
    except Exception as exc:  # no CUDA stack or a failed probe: the host plan, said once
        log_throttle(logger, "fit_residency_gpu_probe", logging.WARNING, "fit residency: the GPU probe failed (%s: %s); the fit is planned on the host", type(exc).__name__, exc)
        usable = False
    if forced == "0":
        record["reason"] = "MLFRAME_FIT_RESIDENT=0"
    elif not usable:
        record["reason"] = "no usable GPU"
    else:
        try:
            from ._fe_plan._fit_chain import plan_fit_chain
            from ._fe_plan._machines import decision_rows, probe_machine

            facts = probe_machine()
            chain = plan_fit_chain(facts, int(n_rows), int(n_cols), decision_rows(None, int(n_rows)))
            record.update(
                machines=dict(chain.machines),
                makespan=chain.makespan,
                status=chain.status,
                sources=dict(chain.sources),
                durations=chain.durations,
                resident=chain.resident,
                reason="planner: every stage on a card" if chain.resident else "planner: " + ", ".join(f"{s}->{m}" for s, m in chain.machines.items()),
            )
        except Exception as exc:  # the optional plan never breaks a fit: host default
            logger.warning("fit residency: the stage chain could not be planned (%s: %s); the host default stands", type(exc).__name__, exc)
            record["reason"] = f"planner failed: {type(exc).__name__}"
        if forced == "1":
            record.update(resident=True, reason="MLFRAME_FIT_RESIDENT=1")
    with _LOCK:
        _STATE["record"] = record
    return record


def clear_fit_residency() -> None:
    """Forget the decision of the fit (called when the fit ends)."""
    with _LOCK:
        _STATE["record"] = None


def current_stage_machine() -> "str | None":
    """The machine the plan gives the stage the calling thread is in (the outermost open execution-log interval that belongs to a chain stage), else the fit-wide answer (a card when resident), else ``None``."""
    record = _STATE["record"]
    if not record:
        return None
    machines = record.get("machines") or {}
    if machines:
        from . import _fe_execution_log as xlog
        from ._fe_plan._fit_chain import stage_of_interval

        for name in xlog.open_names():
            stage = stage_of_interval(name)
            if stage is not None and stage.name in machines:
                return str(machines[stage.name])
    return "gpu" if record.get("resident") else None


def default_placement(placement: "dict | None") -> "dict | None":
    """``placement`` of a kernel decision, defaulted to device-in / device-out when the caller gave none and the stage it runs in is planned on a card (its data is there and the result stays there); a caller that
    names its operands or residencies keeps them, and a stage planned on the host keeps the host default."""
    if placement:
        return placement
    machine = current_stage_machine()
    if machine is not None and machine.startswith("gpu"):
        return {"data_in_residency": "device", "data_out_residency": "device"}
    return placement


def record_realized(events: "list[dict]", n_rows: int, n_cols: int) -> None:
    """Fold the realized walls of the chain stages of the fit that just ran into the stage store, under the machine each was planned on (nothing when no plan was made)."""
    record = _STATE["record"]
    if not record or not record.get("machines"):
        return
    try:
        from ._fe_plan._fit_chain import record_chain_walls

        record_chain_walls(events, record["machines"], int(n_rows), int(n_cols))
    except Exception as exc:  # best-effort: the store only improves the next plan
        logger.debug("fit residency: realized walls not recorded (%s)", exc)


__all__ = ["clear_fit_residency", "current_stage_machine", "decide_fit_residency", "default_placement", "record_realized"]
