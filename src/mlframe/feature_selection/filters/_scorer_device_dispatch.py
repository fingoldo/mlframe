"""Host-or-device choice of the FE scorers that gained a device path (grouped quantile, k-fold OOF MI, CMIM), each from its OWN kernel-tuning entry.

Each scorer's host path is its own code (per-column numpy binning, a fold pool, a per-candidate CMI loop), not the plug-in MI batch kernel, so the
choice cannot borrow ``lookup_mi_classif_backend``: that entry measures the batch kernel against the device and answered "host" for every multi-column
size on this machine, which kept the device paths (3.7x-170x faster than these scorers' host code) from ever running in the fit. The sweep here times
the scorer itself with the backend forced (``forced_backend``), on synthetic inputs of the swept size.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import threading
from typing import Any, Callable, Iterator, Optional

import numpy as np
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

_FORCED: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("mlframe_scorer_forced_backend", default=None)
#: n_rows x n_columns from which the device is the fallback choice when the tuning cache has no entry (the device won 3.7x-170x at 30000-100000 rows
#: and 150-220 columns; small inputs stay on the host).
_DEVICE_MIN_WORK = 1_000_000
_CODE_VERSION = "fe_scorer_device_backend-v1"


@contextlib.contextmanager
def forced_backend(choice: str) -> Iterator[None]:
    """Force ``"host"`` or ``"device"`` for the scorers called inside (the sweep's timing, tests)."""
    token = _FORCED.set(choice)
    try:
        yield
    finally:
        _FORCED.reset(token)


_SPECS: dict = {}
_SPECS_LOCK = threading.Lock()
_SPEC_ROWS = [10_000, 30_000, 100_000]
_SPEC_COLS = [20, 100, 300]


def _spec_fallback(n_rows: int, n_cols: int) -> str:
    """The work-size choice before a sweep has run: the device from ``_DEVICE_MIN_WORK`` cells."""
    return "device" if int(n_rows) * int(n_cols) >= _DEVICE_MIN_WORK else "host"


def scorer_spec_kwargs(name: str, sweep: "Callable[[], list]") -> dict:
    """The ``kernel_tuner`` keywords of the entry ``fe_scorer_device_<name>`` of a scorer. The scorer module passes them to ``kernel_tuner`` itself (tuner discovery reads the source of a module for a call
    to ``kernel_tuner`` and imports only those) and hands the spec to :func:`remember_scorer_spec`. The entry used to be asked for by name through ``get_or_tune`` with no spec, so ``ensure`` /
    ``refresh-all`` never swept it and the coded fallback always decided."""
    return {
        "kernel_name": f"fe_scorer_device_{name}",
        "variant_fns": (),  # the two backends are timed by the sweep callable (the scorer with the backend forced)
        "tuner": sweep,
        "axes": {"n_rows": list(_SPEC_ROWS), "n_cols": list(_SPEC_COLS)},
        "fallback": _spec_fallback,
        "gpu_capable": True,
        "salt": 1,
        "cli_label": f"fe_scorer_device_{name}",
    }


def remember_scorer_spec(name: str, spec: Any) -> Any:
    """Keep the registered spec of scorer ``name`` for :func:`scorer_device_choice`."""
    with _SPECS_LOCK:
        _SPECS[name] = spec
    return spec


def scorer_device_choice(name: str, n_rows: int, n_cols: int, sweep: "Callable[[], list] | None" = None, *, operands: object = None) -> bool:
    """True when scorer ``name`` should run on the device for this size: the forced backend, else no usable GPU -> host, else the scorer's own
    kernel-tuning entry over (n_rows, n_cols) (async sweep ``sweep``), else the work fallback."""
    forced = _FORCED.get()
    if forced is not None:
        return forced == "device"
    try:
        from ._gpu_policy import cuda_available_for_run

        if not cuda_available_for_run():
            return False
    except Exception as exc:
        log_throttle(logger, "_scorer_device_dispatch.except_48", logging.WARNING, "scorer %s: GPU availability check failed (%r); host", name, exc)
        return False
    fallback = "device" if int(n_rows) * int(n_cols) >= _DEVICE_MIN_WORK else "host"
    with _SPECS_LOCK:
        spec = _SPECS.get(name)
    if spec is not None:
        try:
            return bool(str(spec.choose(**({"operands": operands} if operands is not None else {}), n_rows=int(n_rows), n_cols=int(n_cols))) == "device")
        except Exception as exc:
            log_throttle(logger, "_scorer_device_dispatch.spec_choose_failed", logging.WARNING, "scorer %s: tuning-entry choice failed (%r); work-size fallback %s", name, exc, fallback)
            return fallback == "device"
    if sweep is None:
        return fallback == "device"
    try:
        from pyutilz.performance.kernel_tuning.cache import KernelTuningCache

        res = KernelTuningCache.load_or_create().get_or_tune(
            f"fe_scorer_device_{name}",
            dims={"n_rows": int(n_rows), "n_cols": int(n_cols)},
            tuner=sweep,
            axes=["n_rows", "n_cols"],
            fallback={"kernel_choice": fallback},
            code_version=_CODE_VERSION,
            async_sweep=True,
        )
        choice = res if isinstance(res, str) else (str(res.get("kernel_choice", fallback)) if res else fallback)
        return choice == "device"
    except Exception as exc:
        log_throttle(logger, "_scorer_device_dispatch.selection_failed", logging.WARNING, "scorer %s: backend selection failed (%r); work-size fallback %s", name, exc, fallback)
        return fallback == "device"


def sweep_scorer(run: Callable[[Any], Any], make_inputs: Callable[[dict], Any]) -> list:
    """Per-host host-vs-device sweep of one scorer over (n_rows, n_cols): ``run(inputs)`` is the scorer call, timed with each backend forced; [] when the
    sweep helper is unavailable."""
    try:
        from pyutilz.dev.benchmarking import sweep_backend_grid
    except Exception as exc:
        logger.debug("scorer sweep unavailable (%s: %s)", type(exc).__name__, exc)
        return []

    def _host(*inputs):
        """The scorer with the host forced."""
        with forced_backend("host"):
            return run(inputs)

    warmed: list = []

    def _device(*inputs):
        """The scorer with the device forced; the first call of the sweep is made once untimed, so the one-off kernel compilation and context set-up are not charged to the smallest grid cell (a stored "host" at 10000 rows x 20 columns came from exactly that)."""
        with forced_backend("device"):
            if not warmed:
                warmed.append(True)
                run(inputs)
            return run(inputs)

    return list(
        sweep_backend_grid(
            {"host": _host, "device": _device},
            {"n_rows": [10000, 30000, 100000], "n_cols": [20, 100, 300]},
            make_inputs,
            reference="host",
            repeats=2,
            equiv_rtol=1e-9,
            equiv_atol=1e-12,
            decision_key="backend_choice",
        )
        or []
    )


def synthetic_scorer_frame(dims: dict, seed: int = 0) -> tuple:
    """``(raw (n, 20), engineered (n, n_cols), y)`` frames for the sweeps: engineered columns named ``"{source}__e{j}"`` after the raw ones, a binary
    target driven by the first raw column."""
    import pandas as pd

    n, k = int(dims["n_rows"]), int(dims["n_cols"])
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame(rng.standard_normal((n, 20)).astype(np.float32), columns=[f"r{i}" for i in range(20)], copy=False)
    eng = pd.DataFrame(rng.standard_normal((n, k)).astype(np.float32), columns=[f"r{j % 20}__e{j}" for j in range(k)], copy=False)
    y = (raw["r0"].to_numpy() + rng.standard_normal(n) > 0).astype(np.int64)
    return raw, eng, y
