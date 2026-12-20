"""The heavy-tail verdicts of the univariate basis columns, computed in device batches before the per-column work runs on the edge pool; carved out of the package ``__init__`` to keep it under its size budget."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
from mlframe._finite import all_finite

from .._fe_frame_device_store import ROWS_ATTR, frame_fits

logger = logging.getLogger(__name__)

_HEAVY_TAIL_BLOCK_BYTES = 64 * 1024 * 1024


def _run_columns_with_heavy_tail_flags(X: Any, cols: list, flag_cols: list, one_column: Any, out_cols: dict) -> None:
    """Run ``one_column`` over ``cols`` on the edge pool into ``out_cols``, with the heavy-tail verdicts of ``flag_cols`` computed in batches first and dropped afterwards."""
    from .._edge_pool import map_on_edge_pool, until_first_none
    from mlframe.feature_selection.filters.hermite_fe.shared import clear_heavy_tail_flags

    _prefill_heavy_tail_flags(X, flag_cols)
    try:
        for found in until_first_none(map_on_edge_pool(one_column, cols)):
            out_cols.update(found)
    finally:
        clear_heavy_tail_flags()


def _prefill_heavy_tail_flags(X: Any, cols: list) -> None:
    """The heavy-tail verdict of every column the host will route, in device batches bounded in bytes: the per-column median and MAD pass costs 20 ms at 100000 rows, the batch 3 ms."""
    from mlframe.feature_selection.filters.hermite_fe.shared import heavy_tail_flag_seen, precompute_heavy_tail_flags

    if len(cols) < 4:
        return
    n = len(X)
    per_block = max(4, _HEAVY_TAIL_BLOCK_BYTES // max(1, 8 * n))
    for i in range(0, len(cols), per_block):
        part = cols[i : i + per_block]
        block = [np.asarray(X[c].to_numpy(), dtype=np.float64) for c in part]  # Intentional float64: the key is the dtype the per-column call sees
        finite = [all_finite(b) for b in block]
        kept = [b for b, ok in zip(block, finite) if ok]
        native = [X[c].to_numpy() for c, ok in zip(part, finite) if ok]
        kept_names = [c for c, ok in zip(part, finite) if ok]
        rows_tag = getattr(X, "attrs", {}).get(ROWS_ATTR)
        # columns whose flag an earlier sweep of this process computed are restored by the precompute without going up: only the new ones are uploaded
        fresh = [j for j, b in enumerate(kept) if not heavy_tail_flag_seen(b)]
        tags = None if rows_tag is None else [(rows_tag, str(kept_names[j])) for j in fresh]
        stack = _fresh_device_stack([native[j] for j in fresh], tags, frame_fits(len(X), len(cols))) if fresh else None
        if stack is not None and len(fresh) < len(kept):
            known = set(fresh)
            precompute_heavy_tail_flags([kept[j] for j in fresh], device_stack=stack)
            precompute_heavy_tail_flags([b for j, b in enumerate(kept) if j not in known])
        else:
            precompute_heavy_tail_flags(kept, device_stack=stack)


def _fresh_device_stack(native: list, tags: "list | None" = None, use_store: bool = True) -> Any:
    """The ``(k, n)`` double-precision device matrix of the columns: the stored device copies of the frame's own columns, else one float32 block upload (float32 widens exactly), widened on the device; None when neither applies. ``tags`` key the columns by the rows signature and the column name (see ``frame_columns``)."""
    try:
        import cupy as cp

        from .._fe_frame_device_store import frame_columns

        dev = frame_columns(native, None, tags) if use_store else None
        if dev is not None and len(dev) == len(native):
            return cp.stack(dev).astype(cp.float64)  # Intentional float64: the host cast is float64, widening is exact
        if all(c.dtype == np.float32 for c in native):
            return cp.asarray(np.stack(native)).astype(cp.float64)  # Intentional float64: the flags see the host cast's values for half the upload bytes
    except Exception as exc:  # no device or no numpy view of the frame: the block is uploaded as before
        logger.debug("heavy-tail prefill: device block not built (%s: %s)", type(exc).__name__, exc)
    return None
