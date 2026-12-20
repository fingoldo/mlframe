"""Builder of kernel-tuning entries for array-in, array-out twins: ``column_entry`` registers a ``host_device_sweep`` spec for the pair and returns the spec
with a dispatcher that asks the cache per row count and returns a host array (the host answer stands when the device cannot answer)."""

from __future__ import annotations

import logging
import sys
import types
from typing import Any, Callable, Tuple

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from mlframe._numba_parallel_guard import parallel_kernel_entry
from ._ktc_fallback import host_device_sweep, rows_fallback

logger = logging.getLogger(__name__)


def host_readback_variant(load_twin: Callable[[], Callable], stack: Callable[[tuple], Any]) -> Callable[[Any], Any]:
    """The host variant of a device-resident sweep: reads a device block back, runs the host twin ``load_twin()`` on it and stacks its results with ``stack`` (the comparable
    form the device variants return). ``load_twin`` is called per run so the twin's module is imported only when the sweep runs."""

    def run(M: Any) -> Any:
        """The host twin of ``M`` (a device block is read back first), stacked."""
        a = M.get() if hasattr(M, "get") else np.asarray(M)
        return stack(load_twin()(a))

    run.__name__ = "host"
    return run


def column_entry(
    module_name: str,
    kernel_name: str,
    host_fn: Callable,
    dev_fn: Callable,
    sweep_inputs: Callable[[dict], tuple],
    rows: list,
    rtol: float = 1e-9,
    atol: float = 1e-12,
    salt: int = 1,
) -> Tuple[Any, Callable]:
    """``(spec, auto)``: ``auto(x, *args)`` runs ``dev_fn`` when the cache picks the device for ``len(x)`` rows and it answers, else ``host_fn``."""

    # the sweep finds ``_sweep_inputs`` and ``_SWEEP_ROWS`` in the module it is given: each entry gets its own, so one file can hold several entries
    owner = f"{module_name}.{kernel_name}"
    holder = types.ModuleType(owner)
    holder._sweep_inputs = sweep_inputs  # type: ignore[attr-defined]
    holder._SWEEP_ROWS = list(rows)  # type: ignore[attr-defined]
    holder.DEVICE_FALLBACK_ROWS = 10**12  # type: ignore[attr-defined]
    sys.modules[owner] = holder

    def _to_host(out: Any) -> np.ndarray:
        """The device answer as a host array; raises when the device declined, so the sweep records the placement as unavailable."""
        if out is None:
            raise RuntimeError(f"no usable device for {kernel_name}")
        return np.asarray(out.get() if hasattr(out, "get") else out)

    def _sweep_host(*a: Any) -> np.ndarray:
        """The host kernel on host copies of the inputs."""
        return np.asarray(host_fn(*[np.asarray(v) for v in a]))

    def _sweep_device(*a: Any) -> np.ndarray:
        """The device twin on the inputs as given, copied back to the host."""
        return _to_host(dev_fn(*a))

    try:
        from pyutilz.performance.kernel_tuning.registry import kernel_tuner

        spec: Any = kernel_tuner(
            kernel_name=kernel_name,
            variant_fns=(),
            tuner=host_device_sweep(owner, _sweep_host, _sweep_device, rtol=rtol, atol=atol),
            axes={"n_samples": list(rows)},
            fallback=rows_fallback(owner),
            gpu_capable=True,
            salt=salt,
            cli_label=kernel_name,
        )
    except Exception as e:  # best-effort
        logger.warning("%s kernel_tuner registration failed: %s", kernel_name, e)
        spec = None

    def auto(x: Any, *args: Any) -> np.ndarray:
        """The host kernel or the device twin, whichever the tuning cache picks for the row count of ``x``; the host answer stands when the device declines or fails."""
        arr = np.asarray(x)
        if spec is not None and arr.ndim >= 1:
            try:
                if str(spec.choose(n_samples=int(arr.shape[0]))) == "device":
                    dev = dev_fn(arr, *args)
                    if dev is not None:
                        return _to_host(dev)
            except Exception as exc:  # the cache is optional; the host answer stands, and the downgrade is visible at warning level (once per kernel)
                log_throttle(logger, f"ktc_entry.{kernel_name}.device_failed", logging.WARNING, "%s: the device route failed or the tuning-cache choice raised (%s: %s); the host kernel answers", kernel_name, type(exc).__name__, exc)
        # The host kernels of these entries are often prange kernels and the dispatcher is called from thread pools (edge pool, enrichment stages): numba's workqueue layer aborts the process on concurrent entry (macOS CI), so the call holds the entry guard.
        with parallel_kernel_entry():
            return host_fn(arr, *args)  # type: ignore[no-any-return]

    auto._owner = owner  # type: ignore[attr-defined]
    auto._sweep_host = _sweep_host  # type: ignore[attr-defined]
    auto._sweep_device = _sweep_device  # type: ignore[attr-defined]
    return spec, auto
