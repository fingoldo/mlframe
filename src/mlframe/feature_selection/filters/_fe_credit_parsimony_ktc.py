"""Kernel-tuning entry of ``_fe_credit_parsimony.oof_squared_error`` (per-row out-of-fold squared error of a ridge head): host numpy against the device twin, swept in every
placement. Both sides return the ``(n,)`` error vector; the key is the row count."""

from __future__ import annotations

import numpy as np

from ._fe_credit_parsimony import FOLDS, RIDGE
from ._fe_credit_parsimony import oof_squared_error as _host_fn
from ._fe_credit_parsimony_twin_gpu import oof_squared_error_dev as _dev_fn
from ._ktc_entry import column_entry

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [5_000, 50_000, 500_000]
_SWEEP_K = 6


def _host(design, y, folds) -> np.ndarray:
    """The host per-row out-of-fold squared error."""
    return _host_fn(np.asarray(design), np.asarray(y), np.asarray(folds))


def _dev(design, y, folds):
    """The device per-row out-of-fold squared error (None without a usable device)."""
    return _dev_fn(design, y, folds, RIDGE, FOLDS, "double")


def _sweep_inputs(dims: dict) -> tuple:
    """A standardised design, a linear target with noise and fold ids (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    design = rng.standard_normal((n, _SWEEP_K))
    y = design @ rng.standard_normal(_SWEEP_K) + 0.5 * rng.standard_normal(n)  # Intentional float64: the sweep target is formed in double
    return design, y, rng.permutation(n) % FOLDS


_SPEC, _auto = column_entry(__name__, "oof_squared_error_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-6, atol=1e-9, salt=3)


def oof_squared_error_auto(design: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Per-row out-of-fold squared error on the side the cache picks for the row count."""
    return _auto(design, y, folds)  # type: ignore[no-any-return]


__all__ = ["_SPEC", "_SWEEP_ROWS", "oof_squared_error_auto"]
