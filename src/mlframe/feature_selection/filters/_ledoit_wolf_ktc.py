"""Kernel-tuning entry of ``ledoit_wolf_fit``: host numpy fit against the device twin, swept in every placement of the data by ``host_device_sweep``.
``ledoit_wolf_fit_auto`` is the call site: it asks the cache per row count and keeps the host answer when the device cannot answer."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ._ktc_fallback import host_device_sweep, rows_fallback
from ._ledoit_wolf import ledoit_wolf_fit as _host_fit
from ._ledoit_wolf_twin_gpu import ledoit_wolf_fit_dev as _dev_fit

logger = logging.getLogger(__name__)

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 50_000, 500_000]
DEVICE_FALLBACK_ROWS = 10**12
_SALT = 2
_P = 16


def _sweep_inputs(dims: dict) -> tuple:
    """A (n_samples, 16) correlated normal matrix (fixed seed)."""
    rng = np.random.default_rng(0)
    return (rng.standard_normal((int(dims["n_samples"]), _P)) @ rng.standard_normal((_P, _P)),)


def _pack(fit: Any) -> np.ndarray:
    """The four outputs flattened into one host vector."""
    if fit is None:
        raise RuntimeError("no usable device for the Ledoit-Wolf fit")
    loc, cov, prec, shr = fit
    return np.concatenate([np.ravel(np.asarray(v.get() if hasattr(v, "get") else v, dtype=np.float64)) for v in (loc, cov, prec)] + [[float(shr)]])  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double


def _sweep_host(x: np.ndarray) -> np.ndarray:
    """The host fit."""
    return _pack(_host_fit(np.asarray(x)))


def _sweep_device(x: Any) -> np.ndarray:
    """The device fit of the array as placed, returned on the host."""
    return _pack(_dev_fit(x))


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="ledoit_wolf_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-6, atol=1e-9),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="ledoit_wolf_backend",
    )
except Exception as e:  # best-effort
    logger.warning("ledoit_wolf_backend kernel_tuner registration failed: %s", e)
    _SPEC = None


def ledoit_wolf_fit_auto(X: Any) -> "tuple[np.ndarray, np.ndarray, np.ndarray, float]":
    """``ledoit_wolf_fit(X)`` on the side the kernel tuning cache picks for the row count; host arrays out."""
    arr = np.asarray(X)
    if _SPEC is not None and arr.ndim == 2:
        try:
            if str(_SPEC.choose(n_samples=int(arr.shape[0]))) == "device":
                dev = _dev_fit(arr)
                if dev is not None:
                    return dev
        except Exception as exc:  # the cache is optional: the host answer stands
            logger.debug("ledoit_wolf KTC choose failed (%s); host path", exc)
    return _host_fit(arr)


__all__ = ["DEVICE_FALLBACK_ROWS", "_SPEC", "_SWEEP_ROWS", "ledoit_wolf_fit_auto"]
