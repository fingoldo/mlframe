"""cProfile harness for ``votenrank.constrained_weight_blend``.

Run: ``python -m mlframe.votenrank._benchmarks.bench_constrained_weight_blend``
"""
from __future__ import annotations

from mlframe.votenrank._benchmarks._bench_shared import rmse, profile_block

import time

import numpy as np

from mlframe.votenrank.constrained_weight_blend import constrained_weight_blend


def _run(n_samples: int, n_models: int, n_restarts: int, max_nonzero_weights: int | None = None) -> None:
    rng = np.random.default_rng(0)
    y_true = rng.standard_normal(n_samples)
    preds = [y_true + rng.uniform(0.2, 2.0) * rng.standard_normal(n_samples) for _ in range(n_models)]
    constrained_weight_blend(preds, y_true, rmse, n_restarts=n_restarts, random_state=0, max_nonzero_weights=max_nonzero_weights)


if __name__ == "__main__":
    for n_samples, n_models, n_restarts, max_nonzero_weights in [
        (5_000, 20, 5, None),
        (100_000, 50, 5, None),
        (5_000, 20, 5, 5),
        (100_000, 50, 5, 10),
    ]:
        t0 = time.perf_counter()
        _run(n_samples, n_models, n_restarts, max_nonzero_weights)
        wall = time.perf_counter() - t0
        print(
            f"n_samples={n_samples:>9,} n_models={n_models:>3} n_restarts={n_restarts:>2} "
            f"max_nonzero_weights={max_nonzero_weights!s:>4} -> {wall * 1000:9.2f} ms"
        )

    with profile_block(15, header="--- dense (max_nonzero_weights=None) ---"):
        _run(5_000, 20, 5)

    with profile_block(15, header="--- sparse (max_nonzero_weights=5) ---"):
        _run(5_000, 20, 5, max_nonzero_weights=5)
