"""cProfile benchmark for the COMPETITION-ONLY FloatPrecisionDenoiser.fit/transform.

Not for production use — profiles a Kaggle-only denoising utility (mlframe.competition).
Run directly: `python bench_float_precision_denoise.py`.
"""

from __future__ import annotations

import functools


import numpy as np

from mlframe.competition._benchmarks._cprofile_bench_shared import cprofile_main

from mlframe.competition.float_precision_denoise import FloatPrecisionDenoiser


def _make_amex_like(n: int, scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    true_int = rng.integers(0, 100, size=n)
    true_value = true_int / scale
    noise = rng.uniform(0.0, 0.2 / scale, size=n)
    return true_value + noise


def _setup():
    """Noisy inputs built once, outside the profiled window."""
    return [_make_amex_like(n=n, scale=100.0, seed=0) for n in (1_000, 10_000, 100_000)]


def _run_once(inputs) -> None:
    for noisy in inputs:
        for _ in range(3):
            FloatPrecisionDenoiser(max_decimal_pow=6, max_denominator=1000, use_floor=True).fit_transform(noisy)


main = functools.partial(cprofile_main, _run_once, _setup)


if __name__ == "__main__":
    main()
