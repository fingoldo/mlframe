"""Chunked batched CMI scoring of a candidate block against a conditioning support, carved out of ``_mi_greedy_cmi_fe`` to keep that module under its size budget."""
from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

_CMI_CHUNK_LOCK = threading.Lock()
_CMI_CHUNK_START: dict[int, int] = {}  # candidate count -> chunk width that last fitted on the device
_CMI_CHUNK_BY_SHAPE: dict[tuple, int] = {}  # (rows, conditioned) -> the last chunk width that had to be reduced to fit


def _conditioning_is_all_singletons(z_joint: Any, n_rows: int) -> bool:
    """Whether the conditioning support ``z_joint`` holds a distinct value in every one of the ``n_rows`` rows (``False`` for no support, a wrong length or any fault)."""
    if z_joint is None or n_rows < 2:
        return False
    try:
        z = np.asarray(z_joint.get() if hasattr(z_joint, "get") else z_joint).ravel()
        return int(z.shape[0]) == n_rows and int(np.unique(z).size) == n_rows
    except Exception as exc:
        log_throttle(logger, "_mi_greedy_cmi_fe.except_307", logging.WARNING, "conditioning-support check failed (%s); scoring on the device", exc)
        return False


def _batched_cmi_in_chunks(codes: Any, y_bin: np.ndarray, z_joint: Any, batched_cmi_gpu: Any) -> np.ndarray:
    """``batched_cmi_gpu`` over all columns of ``codes``; when the device cannot hold the whole batch's joint histograms (a wide conditioning support makes them ``K x Kx x Kyz`` cells) the
    columns are scored in chunks, halving the chunk until it fits. Every column is scored independently, so the values are the whole-batch values."""
    import cupy as cp

    k = int(codes.shape[1])
    if _conditioning_is_all_singletons(z_joint, int(codes.shape[0])):
        # every row is its own conditioning cell: each cell holds one row, so the conditional MI is exactly 0 for every column (the kernel returns rounding noise of about 1e-15 there, far below every floor the scores are compared with)
        return np.zeros(k, dtype=np.float64)  # Intentional float64: score output contract kept f64 (exact comparison)

    def attempt(step: int) -> "np.ndarray | None":
        """All columns scored in chunks of ``step``; ``None`` when the device ran out of memory."""
        try:
            parts = [batched_cmi_gpu(codes[:, s : s + step], y_bin, z_joint, codes_trusted=True) for s in range(0, k, step)]
        except cp.cuda.memory.OutOfMemoryError:
            logger.debug("batched CMI of %d columns in chunks of %d ran out of device memory", k, step)
            return None
        scored: np.ndarray = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return scored

    # The chunk that fitted last time for this width, else the one that fitted last for this row count and conditioning: a failed whole-batch attempt costs an allocation sweep and a pool reclaim.
    shape_key = (int(codes.shape[0]), z_joint is None)
    with _CMI_CHUNK_LOCK:
        step = min(k, _CMI_CHUNK_START.get(k, _CMI_CHUNK_BY_SHAPE.get(shape_key, k)))
    while True:
        out = attempt(step)
        if out is not None:
            with _CMI_CHUNK_LOCK:
                _CMI_CHUNK_START[k] = step
                if step < k:
                    _CMI_CHUNK_BY_SHAPE[shape_key] = step
            return out
        if step <= 1:
            whole: np.ndarray = batched_cmi_gpu(
                codes, y_bin, z_joint, codes_trusted=True
            )  # nothing left to halve: let the error reach the caller's CPU fallback
            return whole
        step = max(1, step // 2)
        log_throttle(
            logger,
            "cmi_batch_oom_chunking",
            logging.WARNING,
            "batched CMI of %d candidates ran out of device memory; scoring in chunks of %d columns",
            k,
            step,
        )
