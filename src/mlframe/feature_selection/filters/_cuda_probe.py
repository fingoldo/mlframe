"""One answer to "does this process see a CUDA device", shared by the twin modules that used to carry a private copy each."""

from __future__ import annotations

import logging
from typing import Any

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)


def cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device; a failed probe is logged once (debug) and counts as no device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:  # no cupy, no driver or a device fault: the host path serves
        log_throttle(logger, "cuda_probe_failed", logging.DEBUG, "CUDA device probe failed (%s: %s); treated as no device", type(exc).__name__, exc)
        return False


def cuda_ok(cp: Any) -> bool:
    """True when the given cupy module reports at least one CUDA device; a failed probe is logged once (debug) and counts as no device."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:  # no driver or a device fault: the host path serves
        log_throttle(logger, "cuda_ok_failed", logging.DEBUG, "CUDA device probe failed (%s: %s); treated as no device", type(exc).__name__, exc)
        return False


def cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else ``None``."""
    try:
        import cupy as cp
    except ImportError:
        return None
    return cp if cuda_ok(cp) else None


__all__ = ["cuda_available", "cuda_ok", "cupy_or_none"]
