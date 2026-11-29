"""cProfile benchmark for the COMPETITION-ONLY inject_noise_and_recenter.

Not for production use — profiles a Kaggle-only adversarial-trend-defeating
utility (mlframe.competition). Run directly: `python bench_trend_noise_decorrelation.py`.
"""

from __future__ import annotations

import functools


import numpy as np

from mlframe.competition._benchmarks._cprofile_bench_shared import cprofile_main

from mlframe.competition.trend_noise_decorrelation import inject_noise_and_recenter


def _make_segment(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 1.0, size=n)
    peak_positions = rng.choice(n, size=max(1, n // 500), replace=False)
    base[peak_positions] += rng.uniform(3.0, 8.0, size=peak_positions.size)
    return base + np.linspace(0.0, 6.0, n)


def _setup():
    """Segments built once, outside the profiled window."""
    return [(i, _make_segment(n, i)) for n in (150_000, 500_000, 1_000_000) for i in range(5)]


def _run_once(segments) -> None:
    # Profiled at n up to 1M: the cumulative time is dominated by numpy's median (partition) and the RNG draw,
    # both already C-speed vectorized ops; the function is called far below the ~100x/fit threshold
    # that would justify njit/parallel -- no actionable speedup here.
    for seed, segment in segments:
        inject_noise_and_recenter(segment, noise_std=0.5, random_state=seed)


main = functools.partial(cprofile_main, _run_once, _setup)


if __name__ == "__main__":
    main()
