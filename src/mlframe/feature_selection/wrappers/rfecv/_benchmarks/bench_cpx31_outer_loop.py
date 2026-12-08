"""CPX31 bench: the per-outer-iter ``fi_run_order`` keys-rebuild on the growing ``feature_importances`` dict.

The outer while-loop of ``RFECV.fit`` (``_fit_outer_loop.run_outer_loop_iteration``) passed ``fi_run_order=list(state.feature_importances.keys())`` to ``get_next_features_subset`` on EVERY iteration. ``feature_importances`` grows by ~n_splits keys per iteration, so rebuilding the full key list each iter is O(steps^2) over a run. The list is only consumed by ``get_next_features_subset`` when ``fi_decay_rate>0`` (age-weighted voting); the default ``fi_decay_rate=0.0`` never reads it.

FIX: build the list only when ``fi_decay_rate>0``; pass ``None`` otherwise (the consumer already guards on ``None``).

Run: ``CUDA_VISIBLE_DEVICES="" python bench_cpx31_outer_loop.py``. Warm, best-of-N.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

from mlframe.feature_selection.wrappers.rfecv import _fit_outer_loop as outer


def _bench(n_iters: int, keys_per_iter: int, fi_decay_rate: float, repeats: int = 7) -> float:
    """Time the REAL ``_select_candidate_features`` over a ``feature_importances`` dict that grows by ``keys_per_iter`` entries per iteration.

    ``get_next_features_subset`` is stubbed out so only the per-iteration ``fi_run_order`` materialisation guarded by ``fi_decay_rate`` is measured:
    removing the guard makes the ``fi_decay_rate=0`` row as slow as the ``>0`` row.
    """
    original = outer.get_next_features_subset
    outer.get_next_features_subset = lambda **kwargs: []
    try:
        best = float("inf")
        for _ in range(repeats):
            self_ = SimpleNamespace(special_feature_indices=None, fi_decay_rate=fi_decay_rate)
            state = SimpleNamespace(feature_importances={}, nsteps=0, evaluated_scores_mean={}, evaluated_scores_std={}, Optimizer=None)
            t0 = time.perf_counter()
            for it in range(n_iters):
                for f in range(keys_per_iter):
                    state.feature_importances[f"{it}_{f}"] = {}
                outer._select_candidate_features(self_, None, state, None, [], True, False, False, False, None)
            best = min(best, time.perf_counter() - t0)
        return best
    finally:
        outer.get_next_features_subset = original


def main() -> None:
    print(f"{'n_iters':>8} {'keys/it':>8} | {'decay>0 (list built) ms':>24} {'decay=0 (None) ms':>18} {'speedup':>9}")
    for n_iters in (500, 1000, 2000):
        keys_per_iter = 5  # ~n_splits FI runs added per outer iter
        old = _bench(n_iters, keys_per_iter, fi_decay_rate=0.5)
        new = _bench(n_iters, keys_per_iter, fi_decay_rate=0.0)
        print(f"{n_iters:>8} {keys_per_iter:>8} | {old*1e3:>24.3f} {new*1e3:>18.3f} {old/new:>8.1f}x")


if __name__ == "__main__":
    main()
