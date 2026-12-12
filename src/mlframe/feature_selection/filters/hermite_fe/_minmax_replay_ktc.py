"""Kernel-tuning entry of the min-max replay (``2 * (x - lo) / span - 1`` with the optional clip): host njit kernel against the device twin, swept in every placement.
``minmax_device_if_chosen`` returns the device replay where the cache picks the device for the row count, else ``None`` (the serial/parallel host choice stays with the caller).
"""

from __future__ import annotations


from typing import Any
import numpy as np

from .._apply_minmax_twin_gpu import apply_minmax_dev as _dev_fn
from .._ktc_entry import column_entry
from ._minmax_replay import _apply_minmax_njit_serial as _host_fn
import logging

logger = logging.getLogger(__name__)

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 8_000_000]


def _sweep_inputs(dims: dict) -> tuple:
    """A double column on ``[0, 10)`` (fixed seed)."""
    return (np.random.default_rng(0).random(int(dims["n_samples"])) * 10.0,)


def _host(x, lo=0.0, span=10.0, has_clip=True, clip_val=1.0):
    """The host replay."""
    return _host_fn(np.ascontiguousarray(x, dtype=np.float64), lo, span, has_clip, clip_val)  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double


def _dev(x, lo=0.0, span=10.0, has_clip=True, clip_val=1.0):
    """The device replay (None without a device)."""
    return _dev_fn(x, lo, span, has_clip, clip_val)


_SPEC, _auto = column_entry(__name__, "minmax_replay_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.0, atol=0.0)


def minmax_device_if_chosen(x: np.ndarray, lo: float, span: float, has_clip: bool, clip_val: float) -> Any:
    """The device replay of ``x`` when the cache picks the device for ``len(x)`` rows and the device answers, else ``None``."""
    if _SPEC is None:
        return None
    try:
        if str(_SPEC.choose(n_samples=int(np.shape(x)[0]))) == "device":
            return _dev_fn(x, lo, span, has_clip, clip_val)
    except Exception as exc:  # the cache is optional: the host choice stands  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        logger.debug("minmax_device_if_chosen: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    return None


__all__ = ["_SPEC", "_SWEEP_ROWS", "minmax_device_if_chosen"]
