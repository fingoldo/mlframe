"""Bin codes of the columns whose quantile edges are tied, built on the device.

``quantile_bin_batched`` codes the columns with ``nbins + 1`` distinct edges in the compiled (device) quantile-codes block and left the others, the columns with ties, to numpy: the edges
of all of them in one ``np.quantile`` over a double-precision copy, then a ``np.unique`` and a ``np.searchsorted`` per column (1.4 s of the 2.4 s a 100000 x 500 fit spends in that function,
469 tied columns of 30000 rows, with the device idle). Here the edges come from the batched quantile-bin block of ``_qbin_block_gpu`` (the same rule, one sort or radix selection per column block and one fused counting kernel).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from ._oom_retry import oom_resilient, reraise_oom
from mlframe.utils.log_throttle import log_throttle
from ._fast_host_ops import take_columns

logger = logging.getLogger(__name__)

__all__ = ["tied_quantile_codes_device"]


def _stored_block(cp: Any, piece: np.ndarray) -> Any:
    """The ``(columns, n)`` device block of ``piece`` when the frame store (or the cell registry) holds its columns, so it is not uploaded; ``None`` otherwise (float32 only)."""
    if piece.dtype != np.float32:
        return None
    try:
        from ._fe_frame_device_store import _enabled, device_block

        if not _enabled():
            return None
        dev = device_block(piece)
        return None if dev is None else cp.ascontiguousarray(dev.T)
    except Exception as exc:
        log_throttle(logger, "quantile_tied_codes.stored_block_unused", logging.WARNING, "stored block of the tied-edge codes not used (%s: %s); the block is uploaded", type(exc).__name__, exc)
        return None


@oom_resilient
def tied_quantile_codes_device(arr: np.ndarray, nbins: int, dtype: Any) -> "np.ndarray | None":
    """The ``(n, k)`` codes of the float32 or double-precision columns ``arr`` (a float32 block is uploaded as it is, its order statistics are selected by the radix kernels and its edges interpolated in double) by the numpy path's rule, computed on the device in column blocks; ``None`` when the device is not usable.

    The block is ``sync_free_qbin_codes_block`` of ``_qbin_block_gpu`` (one row sort or radix selection per block, the numpy lerp of the edges, the dedup of ``np.unique`` and the
    fused kernel that counts the kept edges ``<= x``): the per-column loop and the padded-edge comparison loop of the first version are not needed."""
    try:
        import cupy as cp

        from ._device_blocks import first_block, run_column_blocks
        from ._qbin_block_gpu import sync_free_qbin_codes_block

        n, k = arr.shape
        out = np.zeros((n, k), dtype=dtype)

        def block_work(lo: int, hi: int) -> int:
            """Codes of the columns ``lo:hi`` into ``out``."""
            stored = _stored_block(cp, arr[:, lo:hi])
            # the block crosses as rows (a row-major slice: one contiguous copy, none when the block is every column) and is transposed on the device; the host transpose of a column block
            # was 3.6 s of the 5.2 s for 100000 x 2400 float32
            dev = stored if stored is not None else cp.ascontiguousarray(cp.asarray(take_columns(arr, slice(lo, hi))).T)
            codes = sync_free_qbin_codes_block(cp, dev, int(nbins), edge_double=dev.dtype == cp.float32)
            out[:, lo:hi] = cp.asnumpy(cp.ascontiguousarray(codes.T.astype(dtype, copy=False)))  # transposed and cast on the device: the copy back is row-major
            return hi - lo

        run_column_blocks(cp, k, first_block(cp, n, k, 8, 5), block_work)  # five copies: the uploaded rows and their device transpose beside the sort buffers
        return out
    except Exception as exc:  # the numpy path answers
        reraise_oom(exc)
        logger.warning("tied quantile codes: device build failed (%s: %s); numpy builds them", type(exc).__name__, exc)
        return None
