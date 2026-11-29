"""cProfile + wall-clock harness for ``training_sample_weight_from_valuation`` -- the scalability
concern is whether the ``max_valued_rows`` cap actually keeps wall-clock roughly FLAT as ``n_train``
grows past it (linear ``propagate_subsample_values`` cost, not the quadratic ``knn_shapley`` cost it
would pay uncapped).

Run: python -m mlframe.data_valuation._benchmarks.profile_training_weight_adapter

Manual-only: the script REPORTS the growth ratio (wall at the largest n_train over wall at the smallest) and never fails on it; a ratio far above the n_train ratio
(100x) means the cap stopped working and the cost is back to quadratic (05-F4). The adapter exposes no valued-row count to check directly.
"""

from __future__ import annotations

import cProfile
import io
import pstats
import time

import functools

import numpy as np

from mlframe.data_valuation._benchmarks._dv_bench_shared import make_blob_fixture

_make_fixture = functools.partial(make_blob_fixture, n_val=2000, n_features=12, seed=0)


def growth_report(walls: dict) -> str:
    """One line comparing the wall-clock growth with the n_train growth between the smallest and the largest size."""
    lo, hi = min(walls), max(walls)
    return f"growth: n_train x{hi / lo:.0f} -> wall x{walls[hi] / walls[lo]:.1f} (flat-ish past the cap expected; ~x{hi / lo:.0f} or more means the cap is not working)"


def bench_wall_vs_n_train() -> dict:
    """Wall-clock at n_train in {20k, 100k, 500k, 2M}, capped at max_valued_rows=20000 -- expected to
    grow much slower than n_train itself (linear propagation, not quadratic valuation) past the cap."""
    from mlframe.data_valuation import training_sample_weight_from_valuation

    walls = {}
    print("n_train, n_val, max_valued_rows, wall_s")
    _X, _y, X_val, y_val = _make_fixture(1000)  # warm numba JIT cheaply first
    training_sample_weight_from_valuation(_X, _y, X_val[:5], y_val[:5], max_valued_rows=200, rng=np.random.default_rng(0))
    for n_train in (20_000, 100_000, 500_000, 2_000_000):
        X_train, y_train, X_val, y_val = _make_fixture(n_train)
        t0 = time.perf_counter()
        training_sample_weight_from_valuation(X_train, y_train, X_val, y_val, max_valued_rows=20_000, rng=np.random.default_rng(1))
        wall = time.perf_counter() - t0
        walls[n_train] = wall
        print(f"{n_train}, {len(y_val)}, 20000, {wall:.4f}")
    print(growth_report(walls))
    return walls


def bench_cprofile():
    """cProfile the largest grid point (n_train=2,000,000), print top-25 by cumtime."""
    from mlframe.data_valuation import training_sample_weight_from_valuation

    X_train, y_train, X_val, y_val = _make_fixture(2_000_000)
    training_sample_weight_from_valuation(X_train[:1000], y_train[:1000], X_val[:5], y_val[:5], max_valued_rows=200, rng=np.random.default_rng(0))  # warm
    pr = cProfile.Profile()
    pr.enable()
    training_sample_weight_from_valuation(X_train, y_train, X_val, y_val, max_valued_rows=20_000, rng=np.random.default_rng(2))
    pr.disable()
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumtime")
    ps.print_stats(25)
    print(s.getvalue())


if __name__ == "__main__":
    bench_wall_vs_n_train()
    bench_cprofile()
