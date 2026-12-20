"""Small helpers carved out of ``_grouped_quantile_fe.py``: scrubbed percentile-rank columns and pooled per-column binning."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from mlframe._finite import all_finite


def _pct_rank_scrubbed(pct: np.ndarray) -> np.ndarray:
    """A within-group percentile-rank column with NaN -> 0.5, +inf -> 1 and -inf -> 0. An all-finite column (the usual case) is returned as it is after one test pass:
    ``nan_to_num`` took 5.6 ms a column at 100000 rows whether or not anything needed replacing."""
    return pct if all_finite(pct) else np.nan_to_num(pct, nan=0.5, posinf=1.0, neginf=0.0)


def _bin_columns_pooled(bin_one: "Callable[[str], Any]", cols: list) -> list:
    """``bin_one`` of every column, in order; the columns are independent and np.quantile / sort release the GIL, so they run on the edge-jobs pool."""
    from concurrent.futures import ThreadPoolExecutor

    from ._adaptive_nbins import _resolve_edge_jobs

    jobs = _resolve_edge_jobs(None, len(cols))
    if jobs > 1 and len(cols) > 1:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            return list(pool.map(bin_one, cols))
    return [bin_one(c) for c in cols]
