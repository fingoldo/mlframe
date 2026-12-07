"""Kernel-tuning entry of the honest MDLP null block (``(plain, corrected)`` null MI of a block of columns over the permuted labels): the column-parallel host kernel
``honest_null_columns_bycol`` against the device root-split pipeline ``honest_null_columns_device``, swept in every placement. The key is the row count.
``honest_null_prefers_device`` is the call site's question: with no usable cache entry the device stays the choice, as before the entry."""

from __future__ import annotations

import logging

from mlframe.utils.log_throttle import log_throttle
from typing import Any

import numpy as np

from ._ktc_fallback import host_device_sweep, rows_fallback

logger = logging.getLogger(__name__)

#: row counts the sweep times (the device pipeline declines below the analytic regime, about 10k rows)
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [30_000, 100_000, 400_000]
#: pre-sweep floor of the row-count fallback: zero keeps the device wherever it answers, the behaviour before this entry
DEVICE_FALLBACK_ROWS = 0
_SALT = 1
_N_CLASSES, _N_PERM, _K_CONT, _K_FIXED = 2, 24, 6, 2


def _to_host(v: Any) -> Any:
    """The host array of a device array, other values unchanged."""
    return v.get() if hasattr(v, "get") else v


def _sweep_inputs(dims: dict) -> tuple:
    """The 21 arguments of the null block (mixed pool: continuous columns one informative and one tied, fixed-code columns, a row subsample for the MI), fixed seed."""
    from ._analytic_mi_null import _min_expected_cell, analytic_null_min_n
    from ._mdlp_honest_bycol_njit import permuted_labels

    n = int(dims["n_samples"])
    rng = np.random.default_rng(0)
    k = _K_CONT + _K_FIXED
    raw = rng.normal(size=(n, _K_CONT))
    raw[:, 0] = np.round(raw[:, 0] * 3)
    y = rng.integers(0, _N_CLASSES, n).astype(np.int64)
    raw[:, 1] += 0.35 * (y == 1)
    fixed = rng.integers(0, 4, (n, _K_FIXED)).astype(np.int8)
    is_cont = np.array([True] * _K_CONT + [False] * _K_FIXED)
    slot = np.array(list(range(_K_CONT)) + list(range(_K_FIXED)), dtype=np.int64)
    qf = np.zeros((k, 3))
    qf[:_K_CONT] = np.quantile(raw, [0.25, 0.5, 0.75], axis=0).T
    y_raw_perm, y_codes_perm = permuted_labels(y, y, (rng.permutation(n) for _ in range(_N_PERM)), _N_PERM)
    ev = np.sort(rng.choice(n, n * 3 // 5, replace=False)).astype(np.int64)
    return (
        raw, is_cont, fixed, np.full(k, 4, dtype=np.int64), y_raw_perm, y_codes_perm, _N_CLASSES, 20, 8, 0.05, 100, 0, int(analytic_null_min_n()), float(_min_expected_cell()),
        qf, np.full(k, 3, dtype=np.int64), qf.copy(), np.full(k, 3, dtype=np.int64), ev, slot, np.zeros(raw.shape, dtype=bool),
    )


def _sweep_host(*args: Any) -> np.ndarray:
    """The host kernel's ``(plain, corrected)`` stacked into one array."""
    from ._mdlp_honest_bycol_njit import honest_null_columns_bycol

    return np.stack(honest_null_columns_bycol(*[_to_host(a) for a in args], True))


def _sweep_device(*args: Any) -> np.ndarray:
    """The device pipeline's ``(plain, corrected)`` stacked into one array (the pipeline takes host arrays and uploads what it needs)."""
    from ._honest_null_device import honest_null_columns_device

    out = honest_null_columns_device(*[_to_host(a) for a in args])
    if out is None:
        raise RuntimeError("the device honest null does not apply to these inputs")
    return np.stack(out)


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="honest_null_columns_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=0.0, atol=1e-12),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="honest_null_columns_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the device stays the choice
    logger.warning("honest_null_columns_backend kernel_tuner registration failed: %s", e)
    _SPEC = None


def honest_null_prefers_device(n_rows: int) -> bool:
    """Whether the cache picks the device pipeline for a block of ``n_rows`` rows (True when the cache cannot answer: the device was the choice before the entry)."""
    if _SPEC is None:
        return True
    try:
        return str(_SPEC.choose(n_samples=int(n_rows))) == "device"
    except Exception as exc:  # the cache is optional
        log_throttle(logger, "honest_null_ktc_choose_failed", logging.WARNING, "honest null KTC choose failed (%s); device path", exc)
        return True


__all__ = ["DEVICE_FALLBACK_ROWS", "_SPEC", "_SWEEP_ROWS", "honest_null_prefers_device"]
