"""Kernel-tuning-cache choice for the Gram matrix ``M @ M.T`` of the row-standardised candidate block in ``_mrmr_degenerate._gram_matrix``.

The cost is ``rows**2 * n`` multiply-adds, so the sweep runs one fixed row count (``_SWEEP_ROWS_OF_M``) over a grid of column counts and a call asks for the column count that holds as much work
(``work_equivalent_n``). The host form is the BLAS product of the block, the device form uploads it, multiplies and reads the square matrix back. Only a single-precision block is swept: the card's
double-precision rate is a fraction of its single-precision one and the host won every double-precision size measured (GTX 1050 Ti, 500 x 100000: 0.33 s on the host against 0.95 s on the device; single
precision 0.14 s against 0.083 s), so a double-precision block stays on the host. ``MLFRAME_GRAM_DEVICE=0|1`` forces a side. GPU-only: without cupy the sweep never runs and the fallback answers.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SWEEP_ROWS_OF_M = 128
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 20_000, 100_000, 400_000]  # column counts of the sweep block (the axis is named n_samples)
_SALT = 1
DEVICE_FALLBACK_ROWS = 100_000  # pre-sweep rule on the work-equivalent column count: the single-precision crossover measured on the development card


def work_equivalent_n(rows: int, n: int) -> int:
    """The column count of the ``_SWEEP_ROWS_OF_M``-row sweep block that holds as many multiply-adds as ``rows x n``."""
    return max(1, (int(rows) * int(rows) * int(n)) // (_SWEEP_ROWS_OF_M * _SWEEP_ROWS_OF_M))


def _sweep_inputs(dims: dict) -> tuple:
    """A single-precision ``(_SWEEP_ROWS_OF_M, n)`` standard-normal block (fixed seed)."""
    return (np.random.default_rng(0).standard_normal((_SWEEP_ROWS_OF_M, int(dims["n_samples"]))).astype(np.float32),)


def _sweep_host(m):
    """The host product."""
    m = m.get() if hasattr(m, "__cuda_array_interface__") else m
    return np.asarray(m @ m.T)


def _sweep_device(m):
    """The device product, read back."""
    import cupy as cp

    m = m.get() if hasattr(m, "__cuda_array_interface__") else m
    d = cp.asarray(m)
    return cp.asnumpy(d @ d.T)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from ._ktc_fallback import host_device_sweep, rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="gram_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-3, atol=1e-2),  # single-precision sums of 400000 products differ in the last digits
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="gram_backend",
    )
except Exception as _exc:
    logger.warning("kernel_tuner spec build for gram_backend failed: %s", _exc)
    _SPEC = None


def use_device_gram(rows: int, n: int, dtype: "np.dtype | type") -> bool:
    """Whether the Gram matrix of a ``(rows, n)`` block of ``dtype`` is multiplied on the device: never in double precision, ``MLFRAME_GRAM_DEVICE=0|1`` forces a side, else the swept verdict."""
    if np.dtype(dtype) != np.float32:
        return False
    forced = os.environ.get("MLFRAME_GRAM_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    n_eq = min(work_equivalent_n(rows, n), max(_SWEEP_ROWS))  # past the grid the last cell holds
    if _SPEC is None:
        return n_eq >= DEVICE_FALLBACK_ROWS
    try:
        return str(_SPEC.choose(n_samples=n_eq)) == "device"
    except Exception as exc:
        logger.debug("gram_backend: KTC choose() failed (%s); the fallback answers", exc)
        return n_eq >= DEVICE_FALLBACK_ROWS
