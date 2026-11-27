"""Single-pass per-cell sum/count accumulation over training rows of one fold."""

from __future__ import annotations

from typing import Optional

import numba
import numpy as np

from mlframe.metrics import NUMBA_NJIT_PARAMS


@numba.njit(**NUMBA_NJIT_PARAMS)
def _cell_sum_cnt_kernel(codes, y, fold_ids, skip_fold, valid, use_valid, n_cells):
    """Accumulate per-cell sum and count over rows with fold_ids != skip_fold (and valid[i] when use_valid), in row order."""
    cell_sum = np.zeros(n_cells, dtype=np.float64)  # Intentional float64: numba kernel body buffer or scalar (crit helper cannot run inside njit)
    cell_cnt = np.zeros(n_cells, dtype=np.float64)  # Intentional float64: numba kernel body buffer or scalar (crit helper cannot run inside njit)
    for i in range(codes.shape[0]):
        if fold_ids[i] == skip_fold:
            continue
        if use_valid and not valid[i]:
            continue
        c = codes[i]
        cell_sum[c] += y[i]
        cell_cnt[c] += 1.0
    return cell_sum, cell_cnt


def fold_cell_sum_cnt(
    codes: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, skip_fold: int, n_cells: int, valid: Optional[np.ndarray] = None, *, trusted_codes: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell (sum, count) of y over rows outside fold ``skip_fold`` (``skip_fold=-1`` keeps every row), optionally restricted to ``valid``.

    Summation runs in row order exactly like ``np.add.at`` on the boolean-masked arrays, so the result is bit-identical. Arrays already contiguous in the kernel's dtypes (int64 codes and fold ids, float64 y, bool valid) are passed without a copy.
    """
    use_valid = valid is not None
    v = np.ascontiguousarray(valid, dtype=np.bool_) if valid is not None else np.ones(1, dtype=np.bool_)
    codes = np.ascontiguousarray(codes, dtype=np.int64)
    n_rows = int(codes.shape[0])
    if int(np.shape(y)[0]) != n_rows or int(np.shape(fold_ids)[0]) != n_rows or (use_valid and int(v.shape[0]) != n_rows):
        raise ValueError("fold_cell_sum_cnt: codes, y, fold_ids and valid must have the same number of rows")
    if n_rows and not trusted_codes and (int(codes.min()) < 0 or int(codes.max()) >= int(n_cells)):  # ``trusted_codes``: the caller built the codes in range (dense factorize codes), two passes saved a call
        raise ValueError(f"fold_cell_sum_cnt: codes must lie in [0, n_cells={int(n_cells)})")
    sums, counts = _cell_sum_cnt_kernel(
        codes,
        # Intentional float64: bit-identical parity oracle against the float64 np.add.at reference
        np.ascontiguousarray(y, dtype=np.float64),
        np.ascontiguousarray(fold_ids, dtype=np.int64),
        int(skip_fold),
        v,
        use_valid,
        int(n_cells),
    )
    return sums, counts
