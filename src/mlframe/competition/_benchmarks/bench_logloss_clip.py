"""cProfile benchmark for the COMPETITION-ONLY clip_probabilities_for_logloss.

Not for production use — profiles a Kaggle-only log-loss metric-gaming utility
(mlframe.competition). Run directly: `python bench_logloss_clip.py`.
"""

from __future__ import annotations

import functools


import numpy as np

from mlframe.competition._benchmarks._cprofile_bench_shared import cprofile_main

from mlframe.competition.logloss_clip import clip_probabilities_for_logloss


def _make_probs(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.beta(a=0.5, b=0.5, size=n)


def _setup():
    """Probabilities built once, outside the profiled window."""
    return [_make_probs(n=n, seed=0) for n in (1_000, 10_000, 100_000, 1_000_000)]


def _run_once(inputs) -> None:
    for probs in inputs:
        for _ in range(5):
            clip_probabilities_for_logloss(probs, lower=0.05, upper=0.95)


main = functools.partial(cprofile_main, _run_once, _setup)


if __name__ == "__main__":
    main()
