"""Kernel-tuning-cache choice of the Fourier axis fit of the extra-basis scan: ``_fit_fourier_for_col`` per column (host) or ``prefetch_axis_fits`` (one device block fit).

The cost is rows x fits, so the sweep runs one fixed number of fits (``_SWEEP_FITS``) over a grid of row counts and a call asks for the row count that holds as many cells (``work_equivalent_rows``).
Host until a sweep has run. ``MLFRAME_FOURIER_AXIS_FIT_DEVICE=0|1`` forces a side.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SWEEP_FITS = 64
_SWEEP_ROWS = [5_000, 30_000, 100_000, 300_000]
_SALT = 1
DEVICE_FALLBACK_ROWS = 10**12


def work_equivalent_rows(n: int, fits: int) -> int:
    """The row count of the ``_SWEEP_FITS``-wide sweep that holds as many cells as ``n x fits``."""
    return max(1, (int(n) * int(fits)) // _SWEEP_FITS)


def _sweep_inputs(dims: dict) -> tuple:
    """Float32 ``(_SWEEP_FITS, n)`` columns, a fifth of them with injected spikes (fixed seed)."""
    n = int(dims["n_samples"])
    rng = np.random.default_rng(0)
    x = rng.standard_normal((_SWEEP_FITS, n)).astype(np.float32)
    x[::5, : max(1, n // 200)] *= 1e4
    return (x,)


def _sweep_host(x):
    """The per-column host fit."""
    from ._orth_extra_basis_fe import _fit_fourier_for_col

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    return np.array([_fit_fourier_for_col(row) for row in x], dtype=np.float64)


def _sweep_device(x):
    """The device block fit."""
    from ._fourier_axis_fit_gpu import prefetch_axis_fits
    from ._orth_extra_basis_fe import _fit_fourier_for_col

    x = x.get() if hasattr(x, "__cuda_array_interface__") else x
    got = prefetch_axis_fits({str(i): row for i, row in enumerate(x)}, (1,), _fit_fourier_for_col)
    return np.array([got[(str(i), 1)] for i in range(x.shape[0])], dtype=np.float64)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    from .._ktc_fallback import host_device_sweep, rows_fallback

    _SPEC: Any = kernel_tuner(
        kernel_name="fourier_axis_fit_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-4, atol=1e-5),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="fourier_axis_fit_backend",
    )
except Exception as _exc:
    logger.warning("kernel_tuner spec build for fourier_axis_fit_backend failed: %s", _exc)
    _SPEC = None


def use_device_axis_fit(n: int, fits: int) -> bool:
    """Whether ``fits`` axis fits of ``n``-row columns run on the device: ``MLFRAME_FOURIER_AXIS_FIT_DEVICE`` forces, else the swept per-host verdict, else the host."""
    forced = os.environ.get("MLFRAME_FOURIER_AXIS_FIT_DEVICE", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    n_eq = min(work_equivalent_rows(n, fits), max(_SWEEP_ROWS))
    if _SPEC is None:
        return n_eq >= DEVICE_FALLBACK_ROWS
    try:
        return str(_SPEC.choose(n_samples=n_eq)) == "device"
    except Exception as exc:
        logger.debug("fourier_axis_fit_backend: KTC choose() failed (%s); the host answers", exc)
        return n_eq >= DEVICE_FALLBACK_ROWS
