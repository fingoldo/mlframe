"""Kernel-tuning-cache choice of the held-out cubic gate of the extra-basis scan: ``_heldout_smooth_r2_fast`` per column (host) or ``prefetch_heldout_r2`` (one device block).

The cost is rows x columns, so the sweep scores one fixed number of columns (``_SWEEP_COLS``) over a grid of row counts and a call asks for the row count that holds as many cells.
Opt-in only (``MLFRAME_HELDOUT_GATE_DEVICE=1``): see :func:`use_device_heldout_gate`.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SWEEP_COLS = 64
_SWEEP_ROWS = [5_000, 30_000, 100_000, 300_000]
_SALT = 2
DEVICE_FALLBACK_ROWS = 10**12


def work_equivalent_rows(n: int, cols: int) -> int:
    """The row count of the ``_SWEEP_COLS``-wide sweep that holds as many cells as ``n x cols``."""
    return max(1, (int(n) * int(cols)) // _SWEEP_COLS)


def _sweep_inputs(dims: dict) -> tuple:
    """Float32 ``(_SWEEP_COLS, n)`` columns, half of them with a smooth link to a fixed target (fixed seed)."""
    n = int(dims["n_samples"])
    rng = np.random.default_rng(0)
    x = rng.standard_normal((_SWEEP_COLS, n)).astype(np.float32)
    return (x,)


def _prep(n: int) -> tuple:
    """The held-out prep of a fixed float32 target of ``n`` rows."""
    from ._orth_extra_basis_fe import _heldout_smooth_r2_prep

    y = np.random.default_rng(1).standard_normal(n).astype(np.float32)
    return _heldout_smooth_r2_prep(y)  # type: ignore[return-value]


def _sweep_host(x):
    """The per-column host gate on the edge pool, as the scan runs it."""
    from ._orth_extra_basis_fe import _heldout_smooth_r2_fast

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    from .._edge_pool import map_on_edge_pool

    prep = _prep(x.shape[1])
    return np.array(map_on_edge_pool(lambda row: _heldout_smooth_r2_fast(row, prep), list(x)), dtype=np.float64)  # the pool the fit scores on


def _sweep_device(x):
    """The device block gate."""
    from ._heldout_gate_gpu import prefetch_heldout_r2
    from ._orth_extra_basis_fe import _heldout_smooth_r2_fast

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    got = prefetch_heldout_r2({str(i): row for i, row in enumerate(x)}, _prep(x.shape[1]), _heldout_smooth_r2_fast)
    return np.array([got[str(i)] for i in range(x.shape[0])], dtype=np.float64)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from .._ktc_fallback import host_device_sweep, rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="heldout_gate_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-4, atol=1e-5),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="heldout_gate_backend",
    )
except Exception as _exc:
    logger.warning("kernel_tuner spec build for heldout_gate_backend failed: %s", _exc)
    _SPEC = None


def use_device_heldout_gate(n: int, cols: int) -> bool:
    """Whether ``cols`` gates of ``n``-row columns run on the device: only when ``MLFRAME_HELDOUT_GATE_DEVICE=1`` forces it.

    Not a default: the swept verdict (device, against the pooled host) does not hold inside a fit, where the stages share the device and the 1/32-rate float64 of this card; interleaved fits at
    100000 x 500 took 1.12 s against 0.76 s for the scan prefetch (wall 120.9 / 135.7 s against 116.7 / 121.7 s). Kept for cards with fast float64."""
    return os.environ.get("MLFRAME_HELDOUT_GATE_DEVICE", "").strip() == "1"
