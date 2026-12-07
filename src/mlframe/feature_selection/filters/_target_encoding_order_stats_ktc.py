"""Kernel-tuning entry of the global order statistics (median, trimmed mean, quantiles, min, max) of a target column: the host numpy path
against the device twin, swept in every placement of the data (host->host, host->gpu, gpu->host, gpu->gpu) by ``host_device_sweep``."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ._ktc_fallback import host_device_sweep, rows_fallback
from ._target_encoding_order_stats import ORDER_STATS, global_order_stats
from ._target_encoding_order_stats_twin_gpu import global_order_stats_dev
from mlframe.utils.array_shape import size_of

logger = logging.getLogger(__name__)

#: row counts the sweep times; the device overtakes the host from about 1e5 rows
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [20_000, 100_000, 400_000, 1_600_000]
#: pre-sweep floor of the row-count fallback (the measured crossover)
DEVICE_FALLBACK_ROWS = 100_000
_SALT = 2


def _sweep_inputs(dims: dict) -> tuple:
    """A standard-normal target column of ``n_samples`` double values (a fixed seed, so every placement times the same data)."""
    rng = np.random.default_rng(0)
    return (rng.standard_normal(int(dims["n_samples"])),)


def _sweep_host(y: np.ndarray) -> np.ndarray:
    """The host reference: the seven order statistics in ``ORDER_STATS`` order."""
    d = global_order_stats(np.asarray(y), list(ORDER_STATS))
    return np.asarray([d[s] for s in ORDER_STATS], dtype=np.float64)  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double


def _sweep_device(y: Any) -> np.ndarray:
    """The device twin on the column as placed; the same seven values, returned on the host (the sweep converts the result to its scenario's side)."""
    d = global_order_stats_dev(y, list(ORDER_STATS))
    if d is None:
        raise RuntimeError("global_order_stats_dev declined: no usable device")
    return np.asarray([d[s] for s in ORDER_STATS], dtype=np.float64)  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="target_order_stats_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-9, atol=1e-12),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="target_order_stats_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("target_order_stats_backend kernel_tuner registration failed: %s", e)
    _SPEC = None

__all__ = ["DEVICE_FALLBACK_ROWS", "_SPEC", "_SWEEP_ROWS", "_sweep_inputs", "_sweep_device", "_sweep_host"]


def order_stats_dispatch(y_arr: Any, stats: Any) -> Any:
    """The global order statistics of ``y_arr`` on the side the kernel tuning cache picks for its row count: the device twin where the cache says the device wins
    (and cupy answers), else the host ``global_order_stats``. Both return the same values to 1e-12."""
    from ._target_encoding_order_stats import global_order_stats

    n = int(size_of(y_arr))
    if _SPEC is not None:
        try:
            if str(_SPEC.choose(n_samples=n)) == "device":
                dev = global_order_stats_dev(y_arr, list(stats))
                if dev is not None:
                    return dev
        except Exception as exc:  # the cache is optional: the host answer stands
            logger.debug("order-stats KTC choose failed (%s); host path", exc)
    return global_order_stats(np.asarray(y_arr), list(stats))
