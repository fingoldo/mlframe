"""Kernel-tuning entry of ``small_power`` (``x ** p`` for p in 2, 3, -1, -2, -3): host numpy power against the fused device kernel, swept in every
placement of the data by ``host_device_sweep``. ``small_power_auto`` is the call site: device-resident input stays on the device (no transfer is worth it),
host input asks the cache per size."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ._device_power_twin_gpu import small_power_dev as _dev_power
from ._ktc_fallback import host_device_sweep, rows_fallback

logger = logging.getLogger(__name__)

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [100_000, 1_000_000, 8_000_000]
DEVICE_FALLBACK_ROWS = 10**12
_SALT = 1
_EXPONENT = 3


def _sweep_inputs(dims: dict) -> tuple:
    """A standard-normal float32 column of ``n_samples`` values (fixed seed)."""
    return (np.random.default_rng(0).standard_normal(int(dims["n_samples"])).astype(np.float32),)


def _sweep_host(x: np.ndarray) -> np.ndarray:
    """The host cube."""
    return np.asarray(np.power(np.asarray(x), _EXPONENT))


def _sweep_device(x: Any) -> np.ndarray:
    """The fused device cube of the array as placed, returned on the host."""
    out = _dev_power(x, _EXPONENT, real="float")
    if out is None:
        raise RuntimeError("no usable device for small_power")
    return np.asarray(out.get() if hasattr(out, "get") else out)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="small_power_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-5, atol=1e-6),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="small_power_backend",
    )
except Exception as e:  # best-effort
    logger.warning("small_power_backend kernel_tuner registration failed: %s", e)
    _SPEC = None

_MULTIPLY = (2, 3, -1, -2, -3)


def small_power_auto(x: Any, p: float) -> Any:
    """Fused device ``x ** p`` for a device array (result stays on the device); for a host array the cache picks the side per size and the result is a host array.
    Returns ``None`` when the fused path does not apply (exponent outside the multiply set, non-float, no CUDA) so the caller keeps its own form."""
    if p not in _MULTIPLY or getattr(x, "dtype", None) is None or x.dtype.kind != "f":
        return None
    real = "float" if x.dtype.itemsize == 4 else "double"
    if hasattr(x, "__cuda_array_interface__"):
        return _dev_power(x, p, real=real)
    if _SPEC is not None:
        try:
            if str(_SPEC.choose(n_samples=int(x.size))) == "device":
                dev = _dev_power(x, p, real=real)
                if dev is not None:
                    return dev.get()
        except Exception as exc:
            logger.debug("small_power KTC choose failed (%s); host path", exc)
    return None


__all__ = ["DEVICE_FALLBACK_ROWS", "_SPEC", "_SWEEP_ROWS", "small_power_auto"]
