"""Device twin of the (category x numeric) OOF residual fit of ``_count_freq_interaction_fe``: every numeric column of one categorical column at once.

The host fit makes one pass over the rows per fold and per pair (six passes of a numba kernel plus their array conversions for each of the ``cats x nums`` pairs). Here one weighted ``bincount`` over
``(column, fold, category)`` keys gives the per-fold, per-category sums and counts of all numeric columns of a block, the training sums of a fold are the total minus that fold's sums, the shrunken
per-category means, the out-of-fold prediction (a gather by ``fold * n_cats + category``) and the residual follow as array operations, and only the residual block and the full-data sums come back.

The sums are double like the host's but are added in a different order, so the values agree with the host's to rounding (the residual is stored in the criterion dtype, float32 by default, where a
difference of the last digit of a few values is possible); the global mean of a column is taken on the host exactly as the host fit takes it. Host or device is chosen per call from the kernel-tuning
entry ``cat_num_interaction_backend`` (work = rows x numeric columns), else from the ``DEVICE_FALLBACK_ROWS`` floor.
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import logging
from typing import Any, Optional

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
from ._ktc_fallback import host_device_sweep, ktc_device_chooser, rows_fallback
from ._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

__all__ = ["cat_num_block_device", "cat_num_device_chosen"]

#: rows x numeric columns from which the device takes the block before a sweep has run.
DEVICE_FALLBACK_ROWS = 2_000_000
#: numeric columns per device block (the float64 block, its validity weights and the keys are about 40 bytes per cell).
BLOCK_COLUMNS = 32
_SWEEP_NUMS = 20
_SWEEP_CATS = 30
_SWEEP_ROWS = [_SWEEP_NUMS * r for r in (5_000, 20_000, 80_000, 320_000)]
_SALT = 1


def prepare_columns(columns: "list[np.ndarray]") -> "tuple[list[np.ndarray], np.ndarray]":
    """``(criterion-dtype columns, global means)`` of the numeric ``columns``: each column's finite mean is taken on the host exactly as the host fit takes it (the mean of the finite values of the
    criterion-dtype column; a column without a NaN is averaged in place, with no boolean copy). They depend on the column alone, so a caller with several categories prepares them once; the device widens the
    values to double itself (half the bytes over the bus)."""
    crit = _crit_np_dtype()
    kept, gm = [], np.empty(len(columns), dtype=np.float64)  # Intentional float64: the host fit's global mean (a float64 of the criterion-dtype mean)
    for j, c in enumerate(columns):
        v = np.ascontiguousarray(np.asarray(c).astype(crit, copy=False))
        fin = np.isfinite(v)
        gm[j] = float(v.mean()) if fin.all() else (float(v[fin].mean()) if fin.any() else 0.0)
        kept.append(v)
    return kept, gm


@oom_resilient
def cat_num_block_device(
    inverse: np.ndarray, n_cats: int, fold_ids: np.ndarray, columns: "list[np.ndarray]", n_folds: int, smoothing: float, *, global_means: "np.ndarray | None" = None, dev_cache: "dict | None" = None, block_key: Any = None
) -> "Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]":
    """``(residual (m, n), full sums (m, n_cats), full counts (m, n_cats), global means (m,))`` of the ``m`` numeric ``columns`` against the category codes ``inverse`` and the fold ids, or ``None``
    when the device cannot take it (no cupy, an allocation failure): the caller then runs the host fit per pair. ``columns`` are the output of :func:`prepare_columns` (criterion dtype) when
    ``global_means`` is given, else raw columns that are prepared here."""
    try:
        import cupy as cp

        crit = _crit_np_dtype()
        m, C, F = len(columns), int(n_cats), int(n_folds)
        if global_means is None:
            columns, gm = prepare_columns(columns)
        else:
            gm = np.asarray(global_means, dtype=np.float64)  # Intentional float64: the host fit's global mean
        # the block is uploaded once per run of categories (``dev_cache`` belongs to the caller's loop) and widened to double on the device
        xs = dev_cache.get(block_key) if dev_cache is not None and block_key is not None else None
        if xs is None:
            xs = cp.asarray(np.stack(columns))
            if dev_cache is not None and block_key is not None:
                dev_cache[block_key] = xs
        # Intentional float64: the group sums are accumulated in double like the host kernel
        x = xs.astype(cp.float64)
        valid = cp.isfinite(x)
        v0 = cp.where(valid, x, 0.0)
        # Intentional float64: the group sums are accumulated in double like the host kernel
        w = valid.astype(cp.float64)
        key = cp.asarray(np.ascontiguousarray(fold_ids, dtype=np.int64)) * C + cp.asarray(np.ascontiguousarray(inverse, dtype=np.int64))
        cells = F * C
        flat = (key[None, :] + (cp.arange(m, dtype=cp.int64) * cells)[:, None]).ravel()
        sums = cp.bincount(flat, weights=v0.ravel(), minlength=m * cells).reshape(m, F, C)
        cnts = cp.bincount(flat, weights=w.ravel(), minlength=m * cells).reshape(m, F, C)
        tot_s, tot_c = sums.sum(axis=1), cnts.sum(axis=1)
        tr_s, tr_c = tot_s[:, None, :] - sums, tot_c[:, None, :] - cnts
        g = cp.asarray(gm)[:, None, None]
        nz = tr_c > 0.0
        raw = cp.where(nz, tr_s / cp.maximum(tr_c, 1.0), g)
        means = cp.where(nz, (tr_c * raw + float(smoothing) * g) / (tr_c + float(smoothing)), g).reshape(m, cells)
        oof = means[:, key]
        resid = cp.where(valid, x - oof, 0.0).astype(crit)
        return cp.asnumpy(resid), cp.asnumpy(tot_s), cp.asnumpy(tot_c), gm
    except Exception as exc:  # no device / out of memory: the host fit answers
        reraise_oom(exc)
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "cat_num_interaction_gpu_unavailable", logging.WARNING, "cat x num device fit unavailable (%s: %s); the host fit runs per pair", type(exc).__name__, exc)
        return None


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _sweep_inputs(dims: dict) -> tuple:
    """``(frame, y, cat column, numeric columns)``: a 30-level category and 20 numeric columns (a tenth of them with NaN) of ``dims["n_samples"] / 20`` rows."""
    import pandas as pd

    n = max(100, int(dims["n_samples"]) // _SWEEP_NUMS)
    rng = np.random.default_rng(0)
    cols = {f"n{j}": rng.standard_normal(n).astype(np.float32) for j in range(_SWEEP_NUMS)}
    for j in range(0, _SWEEP_NUMS, 10):
        cols[f"n{j}"][::17] = np.nan
    frame = pd.DataFrame({"c": rng.integers(0, _SWEEP_CATS, n).astype(str), **cols}, copy=False)
    return (frame, rng.integers(0, 2, n), "c", [f"n{j}" for j in range(_SWEEP_NUMS)])


def _fold_ids(n: int, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """The fold assignment of the host fit (a permutation split)."""
    perm = np.random.default_rng(seed).permutation(n)
    out = np.empty(n, dtype=np.int64)
    out[perm] = np.arange(n) % n_folds
    return out


def _sweep_host(frame: Any, y: Any, cat: str, nums: "list[str]") -> np.ndarray:
    """The host fit of every numeric column of the category, as an (n, m) residual block."""
    from ._count_freq_interaction_fe import cat_num_interaction_fit

    folds = _fold_ids(len(frame))
    return stack_columns([np.asarray(cat_num_interaction_fit(frame, y, cat, num, fold_ids=folds)[0], dtype=np.float64) for num in nums])  # Intentional float64: comparison matrix


def _sweep_device(frame: Any, y: Any, cat: str, nums: "list[str]") -> np.ndarray:
    """The device fit of the same block; a failure raises, so it is never recorded as a host time."""
    from ._target_encoding_fe import _column_to_str, sorted_string_codes

    uniq, inverse = sorted_string_codes(_column_to_str(frame[cat]))
    from ._fe_frame_ops import fe_column_values
    got = cat_num_block_device(inverse, int(uniq.shape[0]), _fold_ids(len(frame)), [fe_column_values(frame, c) for c in nums], 5, 10.0)
    if got is None:
        raise RuntimeError("cat_num_interaction_backend: the device path declined the sweep input")
    return np.asarray(got[0].T, dtype=np.float64)  # Intentional float64: comparison matrix


try:
    from pyutilz.performance.kernel_tuning.registry import kernel_tuner

    _SPEC: Any = kernel_tuner(
        kernel_name="cat_num_interaction_backend",
        variant_fns=(),  # the two backends are timed by the sweep callable
        tuner=host_device_sweep(__name__, _sweep_host, _sweep_device, rtol=1e-5, atol=1e-6, residency=False),  # the columns live in a host frame in both cases
        axes={"n_samples": list(_SWEEP_ROWS)},
        fallback=rows_fallback(__name__),
        gpu_capable=True,
        salt=_SALT,
        cli_label="cat_num_interaction_backend",
    )
except Exception as e:  # best-effort: without a tuner entry the floor decides
    logger.warning("kernel_tuner spec build for cat_num_interaction_backend failed: %s", e)
    _SPEC = None

cat_num_device_chosen = ktc_device_chooser(__name__, "cat_num_interaction_backend", env="MLFRAME_CAT_NUM_DEVICE", pairs=True)
