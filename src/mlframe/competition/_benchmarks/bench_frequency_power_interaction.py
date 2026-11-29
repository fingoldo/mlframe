"""cProfile benchmark for the COMPETITION-ONLY frequency_power_interaction.

Not for production use — profiles a Kaggle-only power-interaction feature builder
(mlframe.competition). Run directly: `python bench_frequency_power_interaction.py`.
"""

from __future__ import annotations

import functools


import numpy as np

from mlframe.competition._benchmarks._cprofile_bench_shared import cprofile_main

from mlframe.competition.frequency_power_interaction import frequency_power_interaction


def _make_feature(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.round(rng.uniform(-3.0, 3.0, size=n), 1)


def _setup():
    """Features built once, outside the profiled window."""
    return [_make_feature(n=n, seed=0) for n in (1_000, 10_000, 100_000, 500_000)]


def _run_once(features) -> None:
    for x in features:
        for _ in range(3):
            frequency_power_interaction(x, feature_range=(-4.0, 4.0), count_clip_range=(1.0, 3.0))


main = functools.partial(cprofile_main, _run_once, _setup)


if __name__ == "__main__":
    main()
