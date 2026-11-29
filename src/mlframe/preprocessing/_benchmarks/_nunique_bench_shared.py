"""Shared pre-fix reference implementation for the ``_get_nunique`` A/B benches
(``bench_paired74.py`` / ``bench_nunique74.py``): the exact ``np.unique``-based OLD impl,
independently duplicated across those scripts, consolidated here so a fix can't silently drift
out of sync across copies.
"""
from __future__ import annotations

import numpy as np


def get_nunique_old(vals, skip_nan=True, skip_vals=None):
    """Pre-fix reference: ``np.unique`` full sort + post-filter, for the OLD side of the A/B."""
    unique_vals = np.unique(vals)
    if skip_nan:
        if unique_vals.dtype.kind in ("f", "c"):
            unique_vals = unique_vals[~np.isnan(unique_vals)]
        else:
            import pandas as pd

            unique_vals = unique_vals[~pd.isna(unique_vals)]
    if skip_vals:
        for val in skip_vals:
            unique_vals = unique_vals[unique_vals != val]
    return len(unique_vals)


def make_nunique_columns(n: int = 200000, seed: int = 0) -> dict:
    """The five-column float frame (``cont``, ``cont2``, ``frac``, ``intlike``, ``wide``) every ``_get_nunique`` / ``is_variable_truly_continuous`` bench times, in one place so the scripts cannot drift apart (19-F8)."""
    rng = np.random.default_rng(seed)
    return {
        "cont": rng.normal(0, 1, n).astype(np.float64),
        "cont2": (rng.normal(100, 30, n)).astype(np.float64),
        "frac": np.round(rng.uniform(0, 1000, n), 3),
        "intlike": rng.integers(0, 500, n).astype(np.float64),
        "wide": rng.uniform(-1e6, 1e6, n).astype(np.float64),
    }
