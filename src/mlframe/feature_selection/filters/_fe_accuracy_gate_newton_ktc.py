"""Kernel-tuning entry of ``fit_logistic_ridge_newton``: host solve against the device twin, swept in every placement of the data by ``host_device_sweep``.
``fit_logistic_ridge_newton_auto`` is the call site: it asks the cache per row count and keeps the host answer when the device cannot answer."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ._ktc_fallback import host_device_sweep, rows_fallback
from ._fe_accuracy_gate_newton import fit_logistic_ridge_newton as _host_fit
from ._fe_accuracy_gate_newton_twin_gpu import fit_logistic_ridge_newton_dev as _dev_fit

logger = logging.getLogger(__name__)

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [20_000, 200_000, 1_000_000]
DEVICE_FALLBACK_ROWS = 10**12
_SALT = 3
_P = 16


def _sweep_inputs(dims: dict) -> tuple:
    """A (n_samples, 16) normal design and a 0/1 target (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    X = rng.standard_normal((n, _P))
    w = rng.standard_normal(_P)
    z = X @ w
    return (X, (z + rng.logistic(size=n) > 0).astype(np.float64))  # Intentional float64: the sweep data is double, the dtype of the host kernel it times


def _pack(fit: Any) -> np.ndarray:
    """Weights and intercept as one host vector (NaN vector when the fit is None)."""
    if fit is None:
        return np.full(_P + 1, np.nan)
    w, b = fit
    w = w.get() if hasattr(w, "get") else w
    return np.concatenate([np.asarray(w, dtype=np.float64).ravel(), [float(b)]])  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double


def _sweep_host(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The host fit."""
    return _pack(_host_fit(np.asarray(X), np.asarray(y), 1.0))


def _sweep_device(X: Any, y: Any) -> np.ndarray:
    """The device fit of the arrays as placed, returned on the host."""
    return _pack(_dev_fit(X, y, 1.0))


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="logistic_newton_backend",
        variant_fns=(),
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-6, atol=1e-8),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="logistic_newton_backend",
    )
except Exception as e:  # best-effort
    logger.warning("logistic_newton_backend kernel_tuner registration failed: %s", e)
    _SPEC = None


def fit_logistic_ridge_newton_auto(X: np.ndarray, y: np.ndarray, C: float = 1.0) -> "tuple[np.ndarray, float] | None":
    """``fit_logistic_ridge_newton`` on the side the kernel tuning cache picks for the row count; host arrays out."""
    if _SPEC is not None:
        try:
            if str(_SPEC.choose(n_samples=int(np.shape(X)[0]))) == "device":
                dev = _dev_fit(X, y, C)
                if dev is not None:
                    w, b = dev
                    return np.asarray(w.get() if hasattr(w, "get") else w), float(b)
        except Exception as exc:  # the cache is optional: the host answer stands
            logger.debug("logistic_newton_backend KTC choose failed (%s); host path", exc)
    return _host_fit(X, y, C)


__all__ = ["DEVICE_FALLBACK_ROWS", "_SPEC", "_SWEEP_ROWS", "fit_logistic_ridge_newton_auto"]
