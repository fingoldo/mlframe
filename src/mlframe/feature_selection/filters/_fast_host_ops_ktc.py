"""Kernel-tuning entry of ``searchsorted_right`` (the bin index of every value of a column against sorted edges): host multi-core search against the device twin,
swept in every placement of the data by ``host_device_sweep``. ``searchsorted_right_auto`` is the call site: it asks the cache per row count."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ._fast_host_ops import searchsorted_right as _host_search
from ._fast_host_ops_twin_gpu import searchsorted_right_dev as _dev_search
from ._ktc_fallback import host_device_sweep, rows_fallback
from mlframe.utils.array_shape import size_of

logger = logging.getLogger(__name__)

#: row counts the sweep times
_SWEEP_ROWS = [50_000, 400_000, 3_200_000]
#: pre-sweep floor of the row-count fallback: the host path until a sweep has measured the device
DEVICE_FALLBACK_ROWS = 10**12
_SALT = 1


def _sweep_inputs(dims: dict) -> tuple:
    """Sorted quantile edges (31 interior cut points) and a standard-normal column of ``n_samples`` values (fixed seed, same data for every placement)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(int(dims["n_samples"]))
    edges = np.quantile(x, np.linspace(0.0, 1.0, 33)[1:-1])
    return edges, x


def _sweep_host(edges: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The host bin indices."""
    return np.asarray(_host_search(np.asarray(edges), np.asarray(x)))


def _sweep_device(edges: Any, x: Any) -> np.ndarray:
    """The device bin indices of the arrays as placed, returned on the host (the sweep converts the result to its scenario's side)."""
    out = _dev_search(edges, x)
    if out is None:
        raise RuntimeError("no usable device for the bin search")
    return np.asarray(out.get() if hasattr(out, "get") else out)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="searchsorted_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=0.0, atol=0.0),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="searchsorted_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("searchsorted_backend kernel_tuner registration failed: %s", e)
    _SPEC = None


def searchsorted_right_auto(edges: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``searchsorted_right(edges, x)`` on the side the kernel tuning cache picks for ``len(x)`` (device where it wins and cupy answers, else the host search); returns a host array."""
    n = int(size_of(x))
    if _SPEC is not None:
        try:
            if str(_SPEC.choose(n_samples=n)) == "device":
                dev = _dev_search(edges, x)
                if dev is not None:
                    return np.asarray(dev.get() if hasattr(dev, "get") else dev)
        except Exception as exc:  # the cache is optional: the host answer stands
            logger.debug("searchsorted KTC choose failed (%s); host path", exc)
    return _host_search(np.asarray(edges), np.asarray(x))


__all__ = ["DEVICE_FALLBACK_ROWS", "_SPEC", "_SWEEP_ROWS", "searchsorted_right_auto"]
