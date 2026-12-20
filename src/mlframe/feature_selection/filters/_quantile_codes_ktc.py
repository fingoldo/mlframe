"""Kernel-tuning-cache dispatch of the quantile-bin coder: the njit block kernel on the host or the radix coder on the device (``quantile_codes_block_gpu``).

Both cost about the same per element, the device adds an upload, a few launches and a read-back, so the crossover is a number of elements (columns x rows). The sweep runs one fixed width
(``_SWEEP_COLUMNS`` columns) over a grid of row counts and the caller asks for the row count that holds as many elements (``work_equivalent_rows``). Measured on the development GPU with the 8-thread host
kernel, 10 bins, equal codes: 8 x 20000 host 1.9 ms against device 7.6 ms; 16 x 100000 16 against 9.4; 64 x 100000 78 against 25; 256 x 100000 288 against 94; 1000 x 100000 1139 against 375 (the fallback
``DEVICE_MIN_ELEMENTS`` of ``_quantile_codes_gpu`` is the crossover of that table). ``MLFRAME_QUANTILE_CODES_DEVICE=0|1`` forces a side.

GPU-only: without cupy the sweep never runs and ``use_device_quantile_codes`` returns False.
"""

from __future__ import annotations

import logging

import numpy as np

from ._ktc_fallback import device_from_rows, host_device_sweep

logger = logging.getLogger(__name__)

_SWEEP_COLUMNS = 64
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [2_000, 10_000, 30_000, 100_000, 400_000]
_N_BINS = 10
_SALT = 1


def work_equivalent_rows(elements: int) -> int:
    """The row count of the ``_SWEEP_COLUMNS``-wide sweep block that holds ``elements`` values."""
    return max(1, int(elements) // _SWEEP_COLUMNS)


def _sweep_inputs(dims: dict) -> tuple:
    """A ``(_SWEEP_COLUMNS, n)`` float32 block of ``dims["n_samples"]`` rows and the output buffers the coders fill."""
    n = int(dims["n_samples"])
    v = np.random.default_rng(0).standard_normal((_SWEEP_COLUMNS, n)).astype(np.float32)
    return (v,)


def _host_variant(v):
    """The njit block kernel; the codes."""
    from ._numba_utils import quantile_codes_block

    codes = np.zeros(v.shape, dtype=np.int16)
    nx = np.zeros(v.shape[0], dtype=np.int64)
    quantile_codes_block(np.ascontiguousarray(v), _N_BINS, codes, nx)
    return codes


def _device_variant(v):
    """The device radix coder; the codes."""
    from ._quantile_codes_gpu import quantile_codes_block_gpu

    v = v.get() if hasattr(v, "__cuda_array_interface__") else v
    codes = np.zeros(v.shape, dtype=np.int16)
    nx = np.zeros(v.shape[0], dtype=np.int64)
    if not quantile_codes_block_gpu(np.ascontiguousarray(v), _N_BINS, codes, nx):
        raise RuntimeError("device quantile codes unavailable")
    return codes


_run_sweep = host_device_sweep(__name__, _host_variant, _device_variant, rtol=0.0, atol=0.0)


def quantile_codes_fallback(n_samples: int) -> str:
    """Pre-sweep fallback: the measured crossover (``DEVICE_MIN_ELEMENTS`` of ``_quantile_codes_gpu``) on the work-equivalent row count."""
    from ._quantile_codes_gpu import DEVICE_MIN_ELEMENTS

    return device_from_rows(int(n_samples) * _SWEEP_COLUMNS, DEVICE_MIN_ELEMENTS)


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    _SPEC: "TunerSpec | None" = kernel_tuner(
        kernel_name="fe_quantile_codes_device",
        variant_fns=(),  # GPU-only cupy path; covered by salt
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=quantile_codes_fallback,
        gpu_capable=True,
        salt=_SALT,
        cli_label="fe_quantile_codes_device",
    )
except Exception as e:
    logger.warning("kernel_tuner spec build for fe_quantile_codes_device failed: %s", e)
    _SPEC = None


def use_device_quantile_codes(elements: int) -> bool:
    """Whether a float32 block of ``elements`` values is coded on the device: the per-host cache, else the measured fallback (the env override is read by the caller)."""
    n_eq = min(work_equivalent_rows(elements), max(_SWEEP_ROWS))  # past the swept grid the verdict of its last cell holds
    if _SPEC is None:
        return quantile_codes_fallback(n_eq) == "device"
    try:
        return str(_SPEC.choose(n_samples=n_eq)) == "device"
    except Exception as exc:
        logger.debug("fe_quantile_codes_device: KTC choose() failed, using the fallback: %s", exc)
        return quantile_codes_fallback(n_eq) == "device"
