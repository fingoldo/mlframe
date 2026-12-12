"""Kernel-tuning-cache choice of the relevance-MI prefill of ``score_candidates_serial``: the fused njit histogram per column (``_relevance_mi_1var_fused``, the host route of
``mi_direct``) or ``resident_observed_mi_and_bins`` over the uploaded code block.

The cost is rows x columns, so the sweep runs one fixed width (``_SWEEP_COLUMNS`` columns) over a grid of row counts and a call asks for the row count that holds as many cells
(``work_equivalent_rows``). Until a sweep has run on the host the route stays on the host. ``MLFRAME_RELEVANCE_PREFILL_DEVICE=0|1`` forces a side.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
from ._ktc_fallback import equivalent_rows_for

logger = logging.getLogger(__name__)

_SWEEP_COLUMNS = 128
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 30_000, 100_000, 300_000]
_N_BINS = 10
_N_CLASSES = 3
_SALT = 1
DEVICE_FALLBACK_ROWS = 10**12  # host until swept


work_equivalent_rows = equivalent_rows_for(_SWEEP_COLUMNS)  # the sweep row count holding as many cells as an n x k call


def _sweep_inputs(dims: dict) -> tuple:
    """An int8 ``(n, _SWEEP_COLUMNS)`` code block with a signal column and the class codes of a three-class target (fixed seed)."""
    n = int(dims["n_samples"])
    rng = np.random.default_rng(0)
    y = rng.integers(0, _N_CLASSES, n).astype(np.int64)
    x = rng.integers(0, _N_BINS, (n, _SWEEP_COLUMNS)).astype(np.int8)
    x[:, 0] = np.clip(y * 3 + rng.integers(0, 3, n), 0, _N_BINS - 1)
    return x, y


def _sweep_host(x, y):
    """The fused njit MI of every column."""
    from ._numba_utils import _relevance_mi_1var_fused

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    y = y.get() if hasattr(y, "__cuda_array_interface__") else y
    # Intentional float64: KTC variant outputs are compared in double
    freqs = np.bincount(y, minlength=_N_CLASSES).astype(np.float64) / y.shape[0]
    # Intentional float64: KTC variant outputs are compared in double
    return np.array([_relevance_mi_1var_fused(x, j, _N_BINS, y, freqs)[0] for j in range(x.shape[1])], dtype=np.float64)


def _sweep_device(x, y):
    """The resident observed MI of the uploaded block."""
    import cupy as cp

    from ._feature_engineering_pairs._pairs_analytic_gpu import resident_observed_mi_and_bins

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    y = y.get() if hasattr(y, "__cuda_array_interface__") else y
    observed, _bins = resident_observed_mi_and_bins(cp.asarray(np.ascontiguousarray(x)), y, _N_CLASSES, _N_BINS)
    # Intentional float64: KTC variant outputs are compared in double
    return np.asarray(observed, dtype=np.float64)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from ._ktc_fallback import host_device_sweep, rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="relevance_prefill_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-4, atol=1e-6),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="relevance_prefill_backend",
    )
except Exception as _exc:
    logger.warning("kernel_tuner spec build for relevance_prefill_backend failed: %s", _exc)
    _SPEC = None


def use_device_relevance_prefill(n: int, k: int) -> bool:
    """Whether the relevance MI of ``k`` columns of ``n`` rows is computed on the device: ``MLFRAME_RELEVANCE_PREFILL_DEVICE`` forces, else the swept per-host verdict, else the host."""
    forced = os.environ.get("MLFRAME_RELEVANCE_PREFILL_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    n_eq = min(work_equivalent_rows(n, k), max(_SWEEP_ROWS))
    if _SPEC is None:
        return n_eq >= DEVICE_FALLBACK_ROWS
    try:
        return str(_SPEC.choose(n_samples=n_eq)) == "device"
    except Exception as exc:
        logger.debug("relevance_prefill_backend: KTC choose() failed (%s); the host answers", exc)
        return n_eq >= DEVICE_FALLBACK_ROWS
