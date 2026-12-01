"""cProfile harness for ``models.lgbm_defaults.default_lgbm_params``.

Run: ``python -m mlframe.models._benchmarks.bench_lgbm_defaults_dart_heuristic``
"""
from __future__ import annotations

import cProfile
import pstats
import time
from io import StringIO

import numpy as np

from mlframe.models.lgbm_defaults import default_lgbm_params

# Fixed probe matrices reused across calls -- the redundancy probe itself (not matrix construction) is what
# this benchmark needs to profile, matching how a caller would pass an already-materialized X.
_rng = np.random.default_rng(0)
_X_WIDE_INDEPENDENT = _rng.normal(size=(1000, 500))
_X_NARROW_REDUNDANT = np.tile(_rng.normal(size=(1000, 20)), (1, 10)) + 0.02 * _rng.normal(size=(1000, 200))


def _run_cheap(n_calls: int) -> None:
    """Time the preset logic alone: no call here runs the correlation probe."""
    for _ in range(n_calls):
        default_lgbm_params(objective="regression")
        default_lgbm_params(objective="regression", n_features=500)
        default_lgbm_params(objective="regression", n_features=500, n_estimators=200)
        # adaptive extra_trees path, small (below floor) and large (at/above floor) tree-count regimes.
        default_lgbm_params(objective="regression", auto_extra_trees=True, n_estimators=30)
        default_lgbm_params(objective="regression", auto_extra_trees=True, n_estimators=300)


def _run_probe(n_calls: int) -> None:
    """Time the redundancy-probe dart path (a ~1000x200 correlation matrix per call, milliseconds each)."""
    for _ in range(n_calls):
        # wide-independent (probe declines) and narrow-redundant (probe triggers).
        default_lgbm_params(objective="regression", auto_dart_redundancy=True, X=_X_WIDE_INDEPENDENT)
        default_lgbm_params(objective="regression", auto_dart_redundancy=True, X=_X_NARROW_REDUNDANT)


if __name__ == "__main__":
    for label, fn, call_counts in (("preset (no probe)", _run_cheap, [1000, 20000, 100000]), ("redundancy probe", _run_probe, [5, 20, 50])):
        for n_calls in call_counts:
            t0 = time.perf_counter()
            fn(n_calls)
            wall = time.perf_counter() - t0
            print(f"{label:>18} n_calls={n_calls:>7} -> {wall * 1000:9.2f} ms")

    profiler = cProfile.Profile()
    profiler.enable()
    _run_cheap(20000)
    _run_probe(20)
    profiler.disable()
    buf = StringIO()
    stats = pstats.Stats(profiler, stream=buf).sort_stats("cumulative")
    stats.print_stats(10)
    print(buf.getvalue())
