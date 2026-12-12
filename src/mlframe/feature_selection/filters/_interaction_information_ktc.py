"""Kernel-tuning entry of ``_interaction_information._marginal_mi_codes`` (plug-in MI of two code arrays and the occupied X-bin count): host numpy against the device twin, swept in every
placement. Both sides return a two-element array ``[mi, occupied]``; the key is the row count.

Second entry, ``pair_ii_null_maxes_backend``: the per-shuffle maxima of the permutation null of ``pooled_pair_ii_null_floor`` (one parallel njit pass per shuffle on the
host, two launches for every shuffle at once on the device, ``_interaction_information_null_gpu``); also keyed by the row count."""

from __future__ import annotations

import logging

import numpy as np

from mlframe.utils.log_throttle import log_throttle

from ._interaction_information import _marginal_mi_codes as _host_fn
from ._interaction_information_twin_gpu import marginal_mi_codes_dev as _dev_fn
from ._ktc_entry import column_entry

logger = logging.getLogger(__name__)

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_KX = 12
_SWEEP_KY = 4


def _host(x_codes, y_codes, k_x, k_y, inv_n) -> np.ndarray:
    """The host ``[mi, occupied]`` pair as an array."""
    mi, occ = _host_fn(np.asarray(x_codes), np.asarray(y_codes), int(k_x), int(k_y), float(inv_n))
    return np.asarray([mi, occ], dtype=np.float64)  # Intentional float64: the MI statistic is compared at double precision


def _dev(x_codes, y_codes, k_x, k_y, inv_n):
    """The device ``[mi, occupied]`` pair as an array (None without a usable device or when the table exceeds shared memory)."""
    r = _dev_fn(x_codes, y_codes, int(k_x), int(k_y), float(inv_n))
    return None if r is None else np.asarray(r, dtype=np.float64)  # Intentional float64: the MI statistic is compared at double precision


def _sweep_inputs(dims: dict) -> tuple:
    """Two dependent ordinal code columns and the table sizes (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.integers(0, _SWEEP_KY, n).astype(np.int32)
    x = ((y * 2 + rng.integers(0, 6, n)) % _SWEEP_KX).astype(np.int32)
    return x, y, _SWEEP_KX, _SWEEP_KY, 1.0 / n


_SPEC, _auto = column_entry(__name__, "marginal_mi_codes_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def marginal_mi_codes_auto(x_codes: np.ndarray, y_codes: np.ndarray, k_x: int, k_y: int, inv_n: float) -> "tuple[float, int]":
    """``(I(X;Y), occupied X bins)`` on the side the cache picks for the row count."""
    r = _auto(x_codes, y_codes, k_x, k_y, inv_n)
    return float(r[0]), int(r[1])


#: pool shape of the permutation-null sweep: columns, pairs, shuffles, bins per column and target classes
_NULL_COLS, _NULL_PAIRS, _NULL_SHUFFLES, _NULL_BINS, _NULL_KY = 24, 60, 25, 8, 2


def _null_host(ys, codes, nb_col, row_a, row_b, k_y, miller_madow) -> np.ndarray:
    """The host per-shuffle maxima: one parallel ``_best_pair_ii`` pass per column of ``ys`` (``(rows, shuffles)``)."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    from ._interaction_information import _best_pair_ii

    ys = np.asarray(ys)
    codes = np.ascontiguousarray(codes, dtype=np.int32)
    nb = np.ascontiguousarray(nb_col, dtype=np.int64)
    ra = np.ascontiguousarray(row_a, dtype=np.int64)
    rb = np.ascontiguousarray(row_b, dtype=np.int64)
    n = int(codes.shape[1])
    maxes = np.empty(int(ys.shape[1]), dtype=np.float64)  # Intentional float64: permutation-null maxima compared with the f64 observed II
    for s in range(maxes.shape[0]):
        with parallel_kernel_entry():
            maxes[s] = _best_pair_ii(codes, nb, ra, rb, np.ascontiguousarray(ys[:, s]), int(k_y), 1.0 / n, n, bool(miller_madow))
    return maxes


def _null_dev(ys, codes, nb_col, row_a, row_b, k_y, miller_madow):
    """The device per-shuffle maxima (None without a usable device or when the pool does not fit)."""
    from ._interaction_information_null_gpu import null_pair_ii_maxes_dev

    return null_pair_ii_maxes_dev(ys, codes, nb_col, row_a, row_b, int(k_y), bool(miller_madow))


def _null_sweep_inputs(dims: dict) -> tuple:
    """A pool of binned columns, half of them informative, its pairs and a block of shuffled labels (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.integers(0, _NULL_KY, n).astype(np.int32)
    codes = rng.integers(0, _NULL_BINS, (_NULL_COLS, n)).astype(np.int32)
    codes[: _NULL_COLS // 2] = (codes[: _NULL_COLS // 2] + y[None, :]) % _NULL_BINS
    a = rng.integers(0, _NULL_COLS, _NULL_PAIRS)
    b = (a + 1 + rng.integers(0, _NULL_COLS - 1, _NULL_PAIRS)) % _NULL_COLS
    ys = np.empty((_NULL_SHUFFLES, n), dtype=np.int32)
    for s in range(_NULL_SHUFFLES):
        ys[s] = rng.permutation(y)
    return ys.T, codes, np.full(_NULL_COLS, _NULL_BINS, dtype=np.int64), a.astype(np.int64), b.astype(np.int64), _NULL_KY, True


_NULL_SPEC, _null_auto = column_entry(__name__, "pair_ii_null_maxes_backend", _null_host, _null_dev, _null_sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-12, salt=1)


def null_maxes_prefer_device(n_rows: int) -> bool:
    """Whether the tuning cache sends the permutation null of ``n_rows`` rows to the device (the caller then builds the shuffle block for it)."""
    if _NULL_SPEC is None:
        return False
    try:
        return str(_NULL_SPEC.choose(n_samples=int(n_rows))) == "device"
    except Exception as exc:  # the cache is optional: the host loop answers
        log_throttle(logger, "ii_null.choose_failed", logging.WARNING, "pair_ii_null_maxes_backend: the tuning-cache choice raised (%s: %s); the host kernel answers", type(exc).__name__, exc)
        return False


def null_pair_ii_maxes_auto(ys: np.ndarray, codes: np.ndarray, nb_col: np.ndarray, row_a: np.ndarray, row_b: np.ndarray, k_y: int, miller_madow: bool) -> np.ndarray:
    """The per-shuffle maxima of the MM-corrected pair II on the side the cache picks for the row count (``ys`` is ``(rows, shuffles)``)."""
    return np.asarray(_null_auto(ys, codes, nb_col, row_a, row_b, int(k_y), bool(miller_madow)), dtype=np.float64)  # Intentional float64: null maxima


__all__ = ["_NULL_SPEC", "_SPEC", "_SWEEP_ROWS", "marginal_mi_codes_auto", "null_maxes_prefer_device", "null_pair_ii_maxes_auto"]
