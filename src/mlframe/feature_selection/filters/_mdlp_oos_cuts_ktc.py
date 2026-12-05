"""Kernel-tuning entry of the held-out MDLP cut search of one column: the production presorted CPU search against the device cut search on the
deduplicated sorted pairs with the same holdout. Swept in every placement of the data by ``host_device_sweep``."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ._ktc_fallback import host_device_sweep, rows_fallback
from ._numba_utils_mdlp import holdout_perm_njit, oos_dedupe_presorted_njit, oos_mdlp_cuts_presorted_njit
from ._mdlp_oos_honest_twin_gpu import oos_mdlp_cuts_dev_hold
from ._mdlp_oos_honest_njit import _presort_columns

logger = logging.getLogger(__name__)

#: row counts the sweep times (the rows of one column)
# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 20_000, 100_000]
#: pre-sweep floor of the row-count fallback: the CPU path (the device has not been shown to win at any tested size)
DEVICE_FALLBACK_ROWS = 10**12
_SALT = 1
_MIN_SPLIT, _MAX_DEPTH, _TOL, _VAL_MIN, _HOLDOUT = 10, 5, 0.0, 5, 0.3
_SEED = 1


def _sweep_inputs(dims: dict) -> tuple:
    """A binary-target column of ``n_samples`` rows with repeated values, its labels and its presorted order (fixed seed, same data for every placement)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    x = np.round(rng.uniform(0, 1, n), 3)
    y = ((x > 0.4) ^ (rng.random(n) < 0.2)).astype(np.int64)
    order = _presort_columns(x.reshape(-1, 1))[0]
    return x, y, order


def _sweep_host(x: np.ndarray, y: np.ndarray, order: np.ndarray) -> np.ndarray:
    """The production CPU search: the presorted path with the holdout drawn by numba's generator (seeded)."""
    _seed_numba(_SEED)
    return np.asarray(oos_mdlp_cuts_presorted_njit(np.asarray(x), np.asarray(y), np.asarray(order), 2, _MIN_SPLIT, _MAX_DEPTH, _TOL, _VAL_MIN, _HOLDOUT),
                      dtype=np.float64)  # Intentional float64: the sweep data is double, the dtype of the host kernel it times


def _sweep_device(x: Any, y: Any, order: Any) -> np.ndarray:
    """The device search on the deduplicated sorted pairs with the same holdout (dedupe on the host, as production does)."""
    xh = np.asarray(x)
    yh = np.asarray(y)
    oh = np.asarray(order)
    xd, yd = oos_dedupe_presorted_njit(xh, yh, oh)
    _seed_numba(_SEED)
    perm, n_hold = holdout_perm_njit(int(xd.shape[0]), _HOLDOUT)
    out = oos_mdlp_cuts_dev_hold(xd, yd, perm[:n_hold], 2, _MIN_SPLIT, _MAX_DEPTH, _TOL, _VAL_MIN)
    if out is None:
        raise RuntimeError("no usable device for the cut search")
    return np.asarray(out, dtype=np.float64)  # Intentional float64: the sweep compares host and device at double precision, so the result vector is double


def _seed_numba(seed: int) -> None:
    """Seed numba's generator (the holdout draw) by calling a jitted seeder."""
    _seeder(int(seed))


def _make_seeder():
    """A jitted function that seeds numba's own generator, which keeps a state separate from numpy's."""
    from numba import njit

    @njit(cache=False)
    def _s(v):
        """Seed numba's generator with ``v``."""
        np.random.seed(v)

    return _s


_seeder = _make_seeder()

try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="mdlp_oos_cuts_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-12, atol=1e-12),
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="mdlp_oos_cuts_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("mdlp_oos_cuts_backend kernel_tuner registration failed: %s", e)
    _SPEC = None

__all__ = ["DEVICE_FALLBACK_ROWS", "_SPEC", "_SWEEP_ROWS", "_sweep_inputs", "_sweep_device", "_sweep_host"]
