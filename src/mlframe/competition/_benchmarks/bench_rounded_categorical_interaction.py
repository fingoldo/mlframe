"""cProfile benchmark for RoundedNumericCategoricalInteraction.

COMPETITION / EXPLORATORY ONLY — see mlframe.competition.rounded_categorical_interaction.

Run: python -m mlframe.competition._benchmarks.bench_rounded_categorical_interaction
"""

from __future__ import annotations

import functools


import numpy as np

from mlframe.competition._benchmarks._cprofile_bench_shared import cprofile_main
import pandas as pd

from mlframe.competition.rounded_categorical_interaction import RoundedNumericCategoricalInteraction


def _setup(n: int = 2_000_000):
    """Series built once, outside the profiled window."""
    rng = np.random.default_rng(0)
    numeric = pd.Series(rng.uniform(0.0, 1000.0, size=n), name="numeric_col")
    categorical = pd.Series(rng.choice([f"cat_{i}" for i in range(500)], size=n), name="cat_col")
    return numeric, categorical


def _run_once(inputs) -> None:
    numeric, categorical = inputs
    RoundedNumericCategoricalInteraction(decimals=2, sep="|").transform(numeric, categorical)


main = functools.partial(cprofile_main, _run_once, _setup)


if __name__ == "__main__":
    main()
