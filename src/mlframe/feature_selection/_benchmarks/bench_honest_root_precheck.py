"""Wall time of the host honest null (``honest_null_columns_bycol``) with and without the packed root precheck, on tie-free and tied continuous columns.

Run: ``python -m mlframe.feature_selection._benchmarks.bench_honest_root_precheck``. Warm call first, then the variants alternate, best of ``REPEATS``; the outputs are checked equal.
"""

from __future__ import annotations

import time

import numpy as np

from mlframe.feature_selection.filters._analytic_mi_null import _min_expected_cell, analytic_null_min_n
from mlframe.feature_selection.filters._mdlp_honest_bycol_njit import honest_null_columns_bycol, permuted_labels

N_ROWS = 50000
N_COLS = 16
N_PERM = 64
REPEATS = 3


def _args(tied: bool) -> tuple:
    """Inputs of one honest-null call: binary target, ``N_COLS`` continuous columns (rounded to one decimal when ``tied``)."""
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(N_ROWS, N_COLS))
    if tied:
        raw = np.round(raw, 1)
    y = (rng.random(N_ROWS) < 0.4).astype(np.int64)
    qf = np.quantile(raw, [0.25, 0.5, 0.75], axis=0).T.copy()
    y_raw_perm, y_codes_perm = permuted_labels(y, y, (rng.permutation(N_ROWS) for _ in range(N_PERM)), N_PERM)
    return (
        raw, np.ones(N_COLS, dtype=bool), np.zeros((N_ROWS, 1), dtype=np.int8), np.full(N_COLS, 4, dtype=np.int64), y_raw_perm, y_codes_perm, 2, 5, 8, 0.05, 15, 0,
        int(analytic_null_min_n()), float(_min_expected_cell()), qf, np.full(N_COLS, 3, dtype=np.int64), qf.copy(), np.full(N_COLS, 3, dtype=np.int64),
        np.arange(N_ROWS, dtype=np.int64), np.arange(N_COLS, dtype=np.int64), np.zeros((N_ROWS, N_COLS), dtype=bool),
    )


def main() -> None:
    """Print the best wall time of each variant per column kind."""
    for tied in (False, True):
        args = _args(tied)
        ref = honest_null_columns_bycol(*args, True)
        honest_null_columns_bycol(*args, False)
        best = {True: np.inf, False: np.inf}
        for _ in range(REPEATS):
            for flag in (True, False):
                t0 = time.perf_counter()
                out = honest_null_columns_bycol(*args, flag)
                best[flag] = min(best[flag], time.perf_counter() - t0)
                if not (np.array_equal(out[0], ref[0]) and np.array_equal(out[1], ref[1])):
                    raise RuntimeError(f"the precheck changed the honest null (precheck={flag}, tied={tied})")
        print(f"{'tied' if tied else 'tie-free'}: precheck on {best[True]:.3f} s, off {best[False]:.3f} s, x{best[False] / best[True]:.2f}")


if __name__ == "__main__":
    main()
