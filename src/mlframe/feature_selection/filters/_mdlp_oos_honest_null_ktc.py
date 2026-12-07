"""Kernel-tuning entry of the held-out-validated honest null (``honest_validated_null_columns``): the parallel host kernel against the fused device twin
``honest_validated_null_columns_fused_dev``, swept in every placement of the data. The key is the row count.

The two draw the holdout of each (permutation, column) from different generators (numba's seeded generator on the host, a counter hash on the device), so their nulls agree in
distribution, not draw by draw. What the honest gate reads from a null is its level per column, so the sweep compares the mean corrected null MI of each column over the permutations,
to the sampling noise of that mean (``rtol`` below), which is the selection-equivalence bar."""

from __future__ import annotations

import logging

from mlframe.utils.log_throttle import log_throttle

import numpy as np

from ._ktc_entry import column_entry
from ._mdlp_oos_honest_null_twin_gpu import honest_validated_null_columns_fused_dev as _dev_fn

logger = logging.getLogger(__name__)

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [2_000, 5_000, 20_000]
_PERMUTATIONS = 64
_CLASSES = 3
_SEED = 5
_COLUMNS = 4  # three continuous (one with missing values) and one fixed code column


def _sweep_inputs(dims: dict) -> tuple:
    """A continuous matrix whose columns follow a three-class target (one with filled missing values), one fixed code column and ``_PERMUTATIONS`` permutations (fixed seed)."""
    n = int(dims["n_samples"])
    rng = np.random.default_rng(0)
    y = rng.integers(0, _CLASSES, size=n).astype(np.int64)
    raw = np.column_stack([rng.normal(size=n) + y * 0.8, rng.normal(size=n) * 2 + (y == 1) * 1.5, np.round(rng.normal(size=n) + y * 0.5, 1)])
    nan_cont = np.zeros((n, 3), dtype=bool)
    miss = rng.choice(n, size=max(1, n // 25), replace=False)
    nan_cont[miss, 1] = True
    raw[miss, 1] = np.nan
    raw[:, 1] = np.where(np.isnan(raw[:, 1]), np.nanmedian(raw[:, 1]), raw[:, 1])
    fixed = rng.integers(0, 4, size=(n, 1)).astype(np.int64)
    is_cont = np.array([True, True, True, False])
    col_slot = np.array([0, 1, 2, 0], dtype=np.int64)
    fixed_nbins = np.array([0, 0, 0, 4], dtype=np.int64)
    perms = np.stack([rng.permutation(n) for _ in range(_PERMUTATIONS)]).astype(np.int64)
    eval_rows = np.arange(n, dtype=np.int64)
    qf = np.zeros((_COLUMNS, 3))
    qr = np.zeros((_COLUMNS, 9))
    qfl = np.zeros(_COLUMNS, dtype=np.int64)
    qrl = np.zeros(_COLUMNS, dtype=np.int64)
    for j in range(3):
        qf[j] = np.quantile(raw[:, j], [0.25, 0.5, 0.75])
        qr[j] = np.quantile(raw[:, j], np.linspace(0.1, 0.9, 9))
        qfl[j], qrl[j] = 3, 9
    return (raw, is_cont, fixed, fixed_nbins, y, y, _CLASSES, perms, 10, 4, 1e-3, 20, 0.3, _SEED, qf, qfl, qr, qrl, eval_rows, col_slot, nan_cont)


def _level(corrected: np.ndarray) -> np.ndarray:
    """The null level of each column: the mean corrected null MI over the permutations."""
    return np.asarray(corrected, dtype=np.float64).mean(axis=0)  # type: ignore[no-any-return]  # Intentional float64: statistic vector compared between the host and the device


def _host(*args):
    """The host null level (numba-RNG holdouts)."""
    from ._mdlp_oos_honest_njit import honest_validated_null_columns

    # the sweep hands every argument over as an array: a 0-d one is a scalar of the kernel (np.ascontiguousarray would make it 1-d)
    scalars = [a.item() if isinstance(a, np.ndarray) and a.ndim == 0 else a for a in args]
    cast = [np.ascontiguousarray(a) if isinstance(a, np.ndarray) else (float(a) if isinstance(a, np.floating) else int(a)) for a in scalars]
    return _level(honest_validated_null_columns(*cast)[1])


def _dev(*args):
    """The device null level (counter-hash holdouts); None without a usable device."""
    names = ("raw_cont", "is_cont", "fixed_codes", "fixed_nbins", "y_raw", "y_codes", "n_classes_total", "perms", "min_split", "max_depth", "tol", "val_min", "holdout_frac", "seed",
             "q_fallback", "q_fallback_len", "q_refine", "q_refine_len", "eval_rows", "col_slot", "nan_cont")
    got = _dev_fn(**dict(zip(names, args)))
    return None if got is None else _level(got[1])


# the null levels are means over 64 permutations whose holdouts come from different generators on the two sides: they differ by the sampling noise (a few 1e-4 of MI), far below the gaps the null levels are compared at
_SPEC, _auto = column_entry(__name__, "mdlp_oos_honest_null_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=0.25, atol=1e-3, salt=3)


def fused_null_chosen(n_rows: int) -> bool:
    """Whether the cache picks the fused device twin for a null over ``n_rows`` rows (False without a tuner entry or a measured win)."""
    if _SPEC is None:
        return False
    try:
        return str(_SPEC.choose(n_samples=int(n_rows))) == "device"
    except Exception as e:  # the cache is optional: the host kernel stands
        log_throttle(logger, "mdlp_oos_honest_null_choice_failed", logging.WARNING, "mdlp_oos_honest_null_backend choice failed (%s): the host kernel stands", type(e).__name__)
        return False
