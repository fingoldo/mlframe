"""cProfile harness for ``inference.time_budget_ensemble.TimeBudgetEnsemble``.

Run: ``python -m mlframe.inference._benchmarks.bench_time_budget_ensemble``
"""
from __future__ import annotations

import time

import numpy as np

from mlframe.inference._benchmarks._profiling import profile_block
from mlframe.inference.time_budget_ensemble import TimeBudgetEnsemble


class _FastModel:
    def predict(self, X):
        return np.zeros(len(X))


class _SlowModel:
    """A model with a real per-call cost, so the time budget actually cuts the ensemble short."""

    def __init__(self, cost_s: float = 0.005):
        self.cost_s = cost_s

    def predict(self, X):
        time.sleep(self.cost_s)
        return np.zeros(len(X))


def _run_cutoff(n_models: int = 20, n_rows: int = 1000, n_calls: int = 5, cost_s: float = 0.005, budget_s: float = 0.05) -> int:
    """Time the early-stop path: ``n_models`` models of ``cost_s`` each against ``budget_s`` (so only about ``budget_s / cost_s`` of them fit); returns the models used on the last call.

    Raises when the cutoff did not happen, because a harness that never takes that branch cannot see a regression in it (16-F1).
    """
    ensemble = TimeBudgetEnsemble([_SlowModel(cost_s) for _ in range(n_models)], time_budget_seconds=budget_s)
    X = np.zeros((n_rows, 10))
    for _ in range(n_calls):
        ensemble.predict(X)
        used = ensemble.last_n_models_used_ or 0
        if not used < n_models:
            raise RuntimeError(f"time budget {budget_s}s did not cut the {n_models}-model ensemble (used {used}): the cutoff branch was not exercised")
    return int(ensemble.last_n_models_used_ or 0)


def _run(n_models: int, n_rows: int, n_calls: int) -> None:
    models = [_FastModel() for _ in range(n_models)]
    ensemble = TimeBudgetEnsemble(models, time_budget_seconds=0.05)
    X = np.zeros((n_rows, 10))
    for _ in range(n_calls):
        ensemble.predict(X)


def _run_value_per_ms(n_models: int, n_rows: int, n_calls: int) -> None:
    """Profiles the opt-in value_per_ms path: score computation plus the constructor-time re-sort, in
    addition to the same predict loop as ``_run``."""
    models = [_FastModel() for _ in range(n_models)]
    rng = np.random.default_rng(0)
    metric_lift = rng.uniform(0.01, 5.0, size=n_models)
    latency_seconds = rng.uniform(0.0001, 0.01, size=n_models)
    X = np.zeros((n_rows, 10))
    for _ in range(n_calls):
        scores = TimeBudgetEnsemble.compute_value_per_ms(metric_lift.tolist(), latency_seconds.tolist())
        ensemble = TimeBudgetEnsemble(models, time_budget_seconds=0.05, value_per_ms=scores)
        ensemble.predict(X)


if __name__ == "__main__":
    t0 = time.perf_counter()
    used = _run_cutoff()
    print(f"[cutoff] 20 models x 5 ms vs 50 ms budget -> {used} models used, {(time.perf_counter() - t0) * 1000 / 5:9.2f} ms / call")

    for n_models, n_rows in [(5, 1000), (20, 1000), (20, 100000)]:
        t0 = time.perf_counter()
        _run(n_models, n_rows, n_calls=200)
        wall = time.perf_counter() - t0
        print(f"n_models={n_models:>3} n_rows={n_rows:>7} -> {wall * 1000:9.2f} ms / 200 calls")

    for n_models, n_rows in [(5, 1000), (20, 1000), (20, 100000)]:
        t0 = time.perf_counter()
        _run_value_per_ms(n_models, n_rows, n_calls=200)
        wall = time.perf_counter() - t0
        print(f"[value_per_ms] n_models={n_models:>3} n_rows={n_rows:>7} -> {wall * 1000:9.2f} ms / 200 calls")

    with profile_block(20):
        _run(20, 1000, n_calls=500)

    with profile_block(20):
        _run_value_per_ms(20, 1000, n_calls=500)
