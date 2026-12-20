"""kernel_tuning_cache choice of the side of the binary L-BFGS fit of ``_linear_probes.ScaledLogistic``: the host objective (numpy BLAS on the host design) against the
device objective of ``_logistic_lbfgs_device`` (the design standardised and held on the device), swept over rows x columns with host-resident inputs, as the callers pass
them. Both sides run scipy's minimiser to the same tolerance; the sweep compares the fitted coefficients. Until a sweep has run the device side is chosen whenever a device
is usable (it won at every measured shape, see ``_logistic_lbfgs_device``).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SALT = 1
# literal-set-ok: row grid of this fit's own sweep, from the 2000-row gate subsample to a mid-size probe
_SWEEP_ROWS = [2_000, 10_000, 50_000]
# literal-set-ok: column grid of this fit's own sweep, from a narrow probe to the wide retention gate
_SWEEP_COLS = [50, 200, 1000]
_MAX_ITER = 200
"""The ``max_iter`` of the probes that reach the L-BFGS fit (the minimiser runs ``50 * max_iter`` iterations at most)."""


def _options() -> dict:
    """The minimiser options of ``ScaledLogistic._minimise`` at the probes' ``max_iter``."""
    return {"maxiter": _MAX_ITER * 50, "gtol": 1e-8}


def _host_variant(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``[coef, intercept]`` of the host objective's fit."""
    from ._linear_probes import ScaledLogistic, _standardise_fit

    mean, scale = _standardise_fit(X)
    A = (np.asarray(X, dtype=np.float64) - mean) / scale  # Intentional float64: the design of the host fit
    coef, intercept = ScaledLogistic(max_iter=_MAX_ITER)._minimise(A, y, 2)
    return np.concatenate([coef.ravel(), intercept])


_host_variant.__name__ = "host"


def _device_variant(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``[coef, intercept]`` of the device objective's fit (raises when the device declines, so the sweep records the side as unavailable)."""
    from ._linear_probes import _standardise_fit
    from ._logistic_lbfgs_device import minimise_binary_device

    mean, scale = _standardise_fit(X)
    got = minimise_binary_device(X, mean, scale, y, 1.0, _options())
    if got is None:
        raise RuntimeError("logistic_lbfgs_backend: the device cannot hold the design")
    return np.concatenate([got[0].ravel(), got[1]])


_device_variant.__name__ = "device"


def _make_inputs(dims: dict) -> tuple:
    """A float32 design of the swept shape and 0/1 codes of a noisy nonlinear function of five of its columns (fixed seed)."""
    rng = np.random.default_rng(0)
    n, m = int(dims["n_samples"]), int(dims["n_cols"])
    X = rng.standard_normal((n, m), dtype=np.float32)
    s = X[:, 0] ** 2 + X[:, 1] * X[:, 2] + 0.5 * X[:, 3] + np.sin(X[:, 4])
    return X, ((s + 0.5 * rng.standard_normal(n)) > np.median(s)).astype(np.int64)


def _run_sweep() -> list:
    """The per-host sweep of both sides over the row x column grid, host-resident inputs."""
    from pyutilz.dev.benchmarking import sweep_backend_grid

    return sweep_backend_grid(
        {"host": _host_variant, "device": _device_variant},
        {"n_samples": list(_SWEEP_ROWS), "n_cols": list(_SWEEP_COLS)},
        _make_inputs,
        reference="host",
        residencies=("host",),
        repeats=3,
        equiv_rtol=1e-6,
        equiv_atol=1e-8,
    )


def _fallback(n_samples: int = 0, n_cols: int = 0, **_dims: Any) -> str:
    """Untuned rule: the device (the caller falls back to the host when no device is usable)."""
    return "device"


try:
    from pyutilz.performance.kernel_tuning.registry import TunerSpec, kernel_tuner

    logistic_lbfgs_spec: "TunerSpec | None" = kernel_tuner(
        kernel_name="logistic_lbfgs_backend",
        variant_fns=(),  # both sides are measured by the sweep
        tuner=_run_sweep,
        axes={"n_samples": list(_SWEEP_ROWS), "n_cols": list(_SWEEP_COLS)},
        fallback=_fallback,
        gpu_capable=True,
        salt=_SALT,
        cli_label="logistic_lbfgs_backend",
    )
except Exception as e:
    logger.warning("logistic_lbfgs_backend: kernel_tuner registration failed, the untuned rule stands: %s", e)
    logistic_lbfgs_spec = None


def device_chosen(n: int, p: int) -> bool:
    """Whether the binary L-BFGS fit of an ``(n, p)`` design runs its objective on the device: a usable device and the cache (or the untuned rule) picks it."""
    from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled

    if gpu_globally_disabled() or not cuda_available_for_run():
        return False
    choice = logistic_lbfgs_spec.choose(n_samples=int(n), n_cols=int(p)) if logistic_lbfgs_spec is not None else _fallback(int(n), int(p))
    return str(choice) == "device"


__all__ = ["device_chosen", "logistic_lbfgs_spec"]
