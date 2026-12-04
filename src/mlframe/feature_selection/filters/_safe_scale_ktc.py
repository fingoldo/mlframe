"""Kernel-tuning entry of ``standardise`` (z-score along axis 0 with zeros in degenerate columns): host numpy against the device twin, swept in every
placement of the data by ``host_device_sweep``. ``standardise_auto`` is the call site: it asks the cache per row count."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numba import njit, prange

from ._ktc_fallback import host_device_sweep, rows_fallback
from ._safe_scale import _REL_TOL
from ._safe_scale import standardise as _host_standardise
from ._safe_scale_twin_gpu import standardise_dev as _dev_standardise

logger = logging.getLogger(__name__)

#: row counts the sweep times
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [20_000, 200_000, 2_000_000]
#: pre-sweep floor of the row-count fallback: the host path until a sweep has measured the device
DEVICE_FALLBACK_ROWS = 10**12
_SALT = 2


@njit(cache=True, nogil=True, parallel=True)
def _standardise_cols_njit(x, rel_tol):
    """Column z-scores of the ``(n, p)`` matrix with the ``standardise`` rule (zeros where the spread is not above ``rel_tol`` of the column's largest magnitude), parallel over columns."""
    n, p = x.shape
    out = np.empty((n, p))
    for j in prange(p):
        mean = 0.0
        mag = 0.0
        for i in range(n):
            v = x[i, j]
            mean += v
            a = abs(v)
            if a > mag:
                mag = a
        mean /= n
        ss = 0.0
        for i in range(n):
            d = x[i, j] - mean
            ss += d * d
        std = np.sqrt(ss / n)
        if std > rel_tol * mag:
            for i in range(n):
                out[i, j] = (x[i, j] - mean) / std
        else:
            for i in range(n):
                out[i, j] = 0.0
    return out


def _host_fast(arr: np.ndarray) -> np.ndarray:
    """``standardise`` on the host: the fused parallel column kernel for a finite-or-not double matrix, the numpy form for every other input."""
    if arr.ndim == 2 and arr.dtype == np.float64 and arr.shape[0] > 1:  # Intentional float64: the fused kernel is typed for double, other dtypes keep the numpy form
        return _standardise_cols_njit(np.ascontiguousarray(arr), _REL_TOL)  # type: ignore[no-any-return]
    return _host_standardise(arr)  # type: ignore[no-any-return]


def _sweep_inputs(dims: dict) -> tuple:
    """A (n_samples, 8) standard-normal double matrix with one constant column (fixed seed, the same data for every placement)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((int(dims["n_samples"]), 8))
    x[:, 3] = 2.5
    return (x,)


def _sweep_host(x: np.ndarray) -> np.ndarray:
    """The host z-score."""
    return np.asarray(_host_fast(np.asarray(x)))


def _sweep_device(x: Any) -> np.ndarray:
    """The device z-score of the array as placed, returned on the host (the sweep converts the result to its scenario's side)."""
    out = _dev_standardise(x)
    if out is None:
        raise RuntimeError("no usable device for standardise")
    return np.asarray(out.get() if hasattr(out, "get") else out)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="standardise_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-9, atol=1e-12),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="standardise_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("standardise_backend kernel_tuner registration failed: %s", e)
    _SPEC = None


def standardise_auto(values: Any) -> np.ndarray:
    """``standardise(values)`` on the side the kernel tuning cache picks for the row count (device where it wins and cupy answers, else host); returns a host array."""
    arr = np.asarray(values)
    if _SPEC is not None and arr.ndim >= 1:
        try:
            if str(_SPEC.choose(n_samples=int(arr.shape[0]))) == "device":
                dev = _dev_standardise(arr)
                if dev is not None:
                    return np.asarray(dev.get() if hasattr(dev, "get") else dev)
        except Exception as exc:  # the cache is optional: the host answer stands
            logger.debug("standardise KTC choose failed (%s); host path", exc)
    return _host_fast(arr)


__all__ = ["DEVICE_FALLBACK_ROWS", "_SPEC", "_SWEEP_ROWS", "standardise_auto"]


from ._ktc_entry import column_entry as _column_entry
from ._safe_scale import unit_interval as _host_unit_interval
from ._safe_scale_twin_gpu import unit_interval_dev as _dev_unit_interval


def _unit_inputs(dims: dict) -> tuple:
    """A standard-normal double column (fixed seed)."""
    return (np.random.default_rng(0).standard_normal(int(dims["n_samples"])),)


_UNIT_SPEC, unit_interval_auto = _column_entry(__name__, "unit_interval_backend", _host_unit_interval, _dev_unit_interval, _unit_inputs, _SWEEP_ROWS)
