"""cProfile harness for ``core.recency_step_weight.recency_step_weight``.

Run: ``python -m mlframe.core._benchmarks.bench_recency_step_weight``
"""
from __future__ import annotations

import cProfile
import pstats
import time
from io import StringIO

import numpy as np
from mlframe._finite import all_finite

from mlframe.core.recency_step_weight import recency_step_weight


def _run(n: int, n_calls: int) -> np.ndarray:
    """Time ``n_calls`` step-weight calls and return the last weights, so the harness can check them (03-F6)."""
    dates = np.arange(n)
    for _ in range(n_calls):
        weights = recency_step_weight(dates, cutoff_date=n - 45)
    return np.asarray(weights)


def _run_tiers(n: int, n_calls: int) -> np.ndarray:
    """Tiered variant; returns the last weights."""
    dates = np.arange(n)
    tiers = [(n - 3000, 1.2), (n - 500, 1.8), (n - 45, 3.0)]
    for _ in range(n_calls):
        weights = recency_step_weight(dates, cutoff_date=n - 45, tiers=tiers)
    return np.asarray(weights)


def _run_smooth(n: int, n_calls: int) -> np.ndarray:
    """Smoothed variant; returns the last weights."""
    dates = np.arange(n).astype(np.float64)
    for _ in range(n_calls):
        weights = recency_step_weight(dates, cutoff_date=float(n - 45), smooth_window=500.0)
    return np.asarray(weights)


def check_weights(weights: np.ndarray) -> None:
    """A wrong-result regression must not pass as a timing: weights are finite, positive and the newest row weighs at least as much as the oldest (03-F6)."""
    if not (all_finite(weights) and (weights > 0).all() and weights[-1] >= weights[0]):
        raise AssertionError("recency_step_weight returned weights that are not finite, positive and recency-ordered")


if __name__ == "__main__":
    for label, fn in [("step", _run), ("tiers", _run_tiers), ("smooth", _run_smooth)]:
        for n, n_calls in [(10000, 2000), (1000000, 2000), (10000000, 500)]:
            t0 = time.perf_counter()
            weights = fn(n, n_calls)
            wall = time.perf_counter() - t0
            check_weights(weights)
            print(f"{label:>6} n={n:>9} n_calls={n_calls:>5} -> {wall * 1000:9.2f} ms")

    for label, fn in [("step", _run), ("tiers", _run_tiers), ("smooth", _run_smooth)]:
        profiler = cProfile.Profile()
        profiler.enable()
        fn(1_000_000, 500)  # the 10M size is already timed above and adds nothing to the call-graph breakdown (03-F1)
        profiler.disable()
        buf = StringIO()
        stats = pstats.Stats(profiler, stream=buf).sort_stats("cumulative")
        stats.print_stats(10)
        print(f"--- {label} ---")
        print(buf.getvalue())
