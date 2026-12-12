"""Kernel-tuning-cache choice of the batched plug-in MI of ``_hermite_fe_mi._plugin_mi_classif_batch_dispatch_uncached``: the njit host kernel or the cupy batch (``_plugin_mi_classif_batch_cuda``).

The cost is rows x columns, so the sweep runs one fixed width (``_SWEEP_COLUMNS`` columns) over a grid of row counts and a call asks for the row count that holds as many cells
(``work_equivalent_rows``). Measured on the development card, single precision, equal MI: 100000 x 64 host 0.109 s against device 0.065 s, 100000 x 300 0.528 against 0.303, 30000 x 300 0.168 against
0.089; in the 100000 x 500 fit (two calls, 671 and 218 columns) the device route took 121.4 and 120.5 s of wall against 123.1 s on the host. The older note that put this route on the host
was measured before the fit's operands and the target stayed resident across calls. ``MLFRAME_MI_BACKEND=njit|cuda`` forces a side. GPU-only: without cupy the sweep never runs and the fallback answers.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from ._ktc_fallback import equivalent_rows_for

logger = logging.getLogger(__name__)

_SWEEP_COLUMNS = 128
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 30_000, 100_000, 300_000]
_N_BINS = 20
_SALT = 1
DEVICE_FALLBACK_ROWS = 10**12  # until a sweep has run on the host the route stays on the host (the fixed rule that served before)


work_equivalent_rows = equivalent_rows_for(_SWEEP_COLUMNS)  # the sweep row count holding as many cells as an n x k call


def _sweep_inputs(dims: dict) -> tuple:
    """A float32 ``(n, _SWEEP_COLUMNS)`` block with a signal column and a two-class target (fixed seed)."""
    n = int(dims["n_samples"])
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, _SWEEP_COLUMNS)).astype(np.float32)
    y = (x[:, 0] + rng.standard_normal(n) > 0).astype(np.int64)
    return x, y


def _sweep_host(x, y):
    """The njit host MI."""
    from .hermite_fe.shared import plugin_mi_classif_batch_njit

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    y = y.get() if hasattr(y, "__cuda_array_interface__") else y
    # Intentional float64: KTC variant outputs are compared in double
    return np.asarray(plugin_mi_classif_batch_njit(np.ascontiguousarray(x), y, _N_BINS), dtype=np.float64)


def _sweep_device(x, y):
    """The cupy batch MI from host operands."""
    from ._hermite_fe_mi import _plugin_mi_classif_batch_cuda

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    y = y.get() if hasattr(y, "__cuda_array_interface__") else y
    # Intentional float64: KTC variant outputs are compared in double
    return np.asarray(_plugin_mi_classif_batch_cuda(np.ascontiguousarray(x), y, _N_BINS), dtype=np.float64)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from ._ktc_fallback import host_device_sweep, rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="plugin_mi_batch_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-3, atol=1e-4),  # the device bins at percentile edges: equal up to ties and rounding
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="plugin_mi_batch_backend",
    )
except Exception as _exc:
    logger.warning("kernel_tuner spec build for plugin_mi_batch_backend failed: %s", _exc)
    _SPEC = None


def use_device_plugin_mi_batch(n: int, k: int) -> bool:
    """Whether the batched plug-in MI of an ``(n, k)`` block runs on the device: the swept per-host verdict, else the host."""
    n_eq = min(work_equivalent_rows(n, k), max(_SWEEP_ROWS))  # past the grid the last cell holds
    if _SPEC is None:
        return n_eq >= DEVICE_FALLBACK_ROWS
    try:
        return str(_SPEC.choose(n_samples=n_eq)) == "device"
    except Exception as exc:
        logger.debug("plugin_mi_batch_backend: KTC choose() failed (%s); the host answers", exc)
        return n_eq >= DEVICE_FALLBACK_ROWS
