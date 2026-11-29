"""cProfile benchmark for ``mlframe.competition.leak_scan``.

COMPETITION/EXPLORATORY USE ONLY -- see ``mlframe.competition`` package docstring.

Run directly: ``python -m mlframe.competition._benchmarks.bench_leak_scan``
"""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd

from mlframe.competition._benchmarks._cprofile_bench_shared import cprofile_main
from mlframe.competition.leak_scan import find_shifted_column_groups, sort_by_density_leak_scan


def _make_sparse_frame(rng: np.random.Generator, n_rows: int, n_cols: int, density: float) -> pd.DataFrame:
    values = rng.uniform(1, 100, size=(n_rows, n_cols))
    mask = rng.random(size=(n_rows, n_cols)) < density
    values[~mask] = np.nan
    return pd.DataFrame(values, columns=[f"c{i}" for i in range(n_cols)])


def _setup():
    """Frames built once, outside the profiled window."""
    rng = np.random.default_rng(42)
    frames = [_make_sparse_frame(rng, n_rows=n_rows, n_cols=n_cols, density=0.2) for n_rows, n_cols in [(500, 50), (2_000, 100), (5_000, 150)]]
    return frames, _make_sparse_frame(rng, n_rows=300, n_cols=25, density=0.5)


def _run_once(inputs) -> None:
    frames, small_df = inputs
    for df in frames:
        sort_by_density_leak_scan(df)
    find_shifted_column_groups(small_df, max_lag=2)


main = functools.partial(cprofile_main, _run_once, _setup)


if __name__ == "__main__":
    main()
