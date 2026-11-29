"""cProfile benchmark for the COMPETITION-ONLY power_rescale_to_target_sum / asymmetric_scale_by_sign.

Not for production use — profiles Kaggle-only post-hoc rescaling utilities (mlframe.competition).
Run directly: `python bench_power_rescale.py`.
"""

from __future__ import annotations

import functools


import numpy as np

from mlframe.competition._benchmarks._cprofile_bench_shared import cprofile_main

from mlframe.competition.power_rescale import asymmetric_scale_by_sign, power_rescale_to_target_sum


def _make_probs(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.beta(a=0.5, b=8.0, size=n)


def _make_signed_preds(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y_true = rng.normal(size=n)
    y_pred = np.where(y_true < 0, y_true * 1.6, y_true * 1.0) + rng.normal(scale=0.05, size=n)
    return y_true, y_pred


def _setup():
    """Inputs built once, outside the profiled window."""
    probs = [_make_probs(n=n, seed=0) for n in (1_000, 10_000, 100_000)]
    signed = [_make_signed_preds(n=n, seed=42) for n in (1_000, 10_000, 50_000)]
    return probs, signed


def _run_once(inputs) -> None:
    probs, signed = inputs
    for p in probs:
        target_sum = float(np.sum(p)) * 1.8
        for _ in range(3):
            power_rescale_to_target_sum(p, target_sum)
    for y_true, y_pred in signed:

        def neg_mse(candidate: np.ndarray, y_true=y_true) -> float:
            return -float(np.mean((y_true - candidate) ** 2))

        for _ in range(3):
            asymmetric_scale_by_sign(y_pred, neg_mse, scale_range=(1.0, 2.0), n_steps=101)


main = functools.partial(cprofile_main, _run_once, _setup)


if __name__ == "__main__":
    main()
