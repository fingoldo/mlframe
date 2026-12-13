"""Fit-entry finiteness scans of the raw frame on the device.

Two fit-entry checks read every raw column on the host: the +/-inf guard of ``_validate_inputs`` (0.17 s at 100000 x 1000) and the non-finite mask the include-numeric NaN guard and the
missingness FE read (0.27 s). The columns go to the frame store (:mod:`._fe_frame_device_store`), which the device stages of the fit read again, and the reductions run there; only a flag per
column and the masks of the columns that have non-finite cells come back. ``None`` from either function sends the caller to its host loop (no device, the store off or too small, a column
that does not cast)."""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_MIN_CELLS = 1 << 20  # below about a million cells the host loop is as fast as the device round trip


def _device_rows(frame: Any, names: Sequence[Any]) -> Any:
    """The ``(k, n)`` device matrix of the columns ``names`` of the pandas ``frame`` in their own dtype (stored once per fit), or ``None``."""
    if not names or not hasattr(frame, "columns") or not hasattr(frame, "iloc") or len(frame) * len(names) < _MIN_CELLS:
        return None
    dtypes = {np.dtype(frame[c].dtype) for c in names}
    if len(dtypes) != 1 or next(iter(dtypes)).kind not in "fiu":
        return None
    from ._fe_frame_device_store import _enabled, frame_matrix

    if not _enabled():
        return None
    return frame_matrix(frame, list(names), rows=True)


def has_inf_columns_device(frame: Any, names: Sequence[Any]) -> "np.ndarray | None":
    """``(k,)`` bool: whether column ``names[j]`` of ``frame`` holds +/-inf; ``None`` when the device route does not apply."""
    try:
        M = _device_rows(frame, names)
        if M is None:
            return None
        import cupy as cp

        return np.asarray(cp.asnumpy(cp.isinf(M).any(axis=1)))
    except Exception as exc:  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        from ._oom_retry import reraise_oom

        reraise_oom(exc)
        logger.debug("device inf scan not used (%s: %s)", type(exc).__name__, exc)
        return None


def nonfinite_masks_device(frame: Any, names: Sequence[Any], dtype: Any) -> "dict | None":
    """``{name: mask}`` of the columns of ``frame`` that hold a cell which is not finite once cast to ``dtype`` (NaN, +/-inf, or a value past the dtype's range), the mask a host bool array;
    ``None`` when the device route does not apply."""
    try:
        M = _device_rows(frame, names)
        if M is None:
            return None
        import cupy as cp

        target = np.dtype(dtype)
        bad = ~cp.isfinite(M.astype(target, copy=False))  # cast first, as the host loop does: a value past the range of ``dtype`` turns into inf there too
        hit = np.flatnonzero(cp.asnumpy(bad.any(axis=1)))
        if hit.size == 0:
            return {}
        masks = cp.asnumpy(bad[cp.asarray(hit)])
        return {names[int(j)]: masks[r] for r, j in enumerate(hit.tolist())}
    except Exception as exc:  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        from ._oom_retry import reraise_oom

        reraise_oom(exc)
        logger.debug("device non-finite scan not used (%s: %s)", type(exc).__name__, exc)
        return None
