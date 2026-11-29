"""cProfile harness for ``preprocessing.unseen_category_imputer.UnseenCategoryImputer``.

Run: ``python -m mlframe.preprocessing._benchmarks.bench_unseen_category_imputer``
"""
from __future__ import annotations

import cProfile
import pstats
import time
from io import StringIO

import numpy as np
import pandas as pd

from mlframe.preprocessing.unseen_category_imputer import UnseenCategoryImputer


def _make_frame(n: int, n_categories: int, seed: int = 0, n_unseen: int = 0) -> pd.DataFrame:
    """Frame of five categorical columns; ``n_unseen`` extra categories (``new_i``) exist only when asked, so a TEST frame can hold categories the TRAIN frame never saw (19-F1)."""
    rng = np.random.default_rng(seed)
    cats = [f"cat_{i}" for i in range(n_categories)] + [f"new_{i}" for i in range(n_unseen)]
    df = pd.DataFrame({f"col_{c}": rng.choice(cats, n) for c in range(5)})
    df["val"] = rng.normal(size=n)
    return df


def fallback_rate(n: int = 5000, n_categories: int = 50) -> float:
    """Mean per-column fallback rate on the bench's own train/test frames; the timings only mean something when it is above zero."""
    train_df = _make_frame(n, n_categories, seed=0)
    test_df = _make_frame(n, n_categories, seed=1, n_unseen=max(5, n_categories // 10))
    columns = [c for c in train_df.columns if c != "val"]
    imputer = UnseenCategoryImputer(columns=columns, track_fallback_stats=True).fit(train_df)
    imputer.transform(test_df)
    return float(np.mean([s["fallback_rate"] for s in imputer.fallback_stats_.values()]))


def _run(n: int, n_categories: int, n_calls: int, similarity_mode: str = "mode", track_fallback_stats: bool = False) -> None:
    train_df = _make_frame(n, n_categories, seed=0)
    test_df = _make_frame(n, n_categories, seed=1, n_unseen=max(5, n_categories // 10))
    columns = [c for c in train_df.columns if c != "val"]
    for _ in range(n_calls):
        if similarity_mode == "nearest":
            UnseenCategoryImputer(
                columns=columns, similarity_mode="nearest", value_column="val", track_fallback_stats=track_fallback_stats
            ).fit(train_df).transform(test_df)
        else:
            UnseenCategoryImputer(columns=columns, track_fallback_stats=track_fallback_stats).fit(train_df).transform(test_df)


if __name__ == "__main__":
    rate = fallback_rate()
    if not rate > 0.0:
        raise SystemExit("the test frame has no unseen category: the fallback branch is never exercised, so the timings below would not include it")
    print(f"fallback rate on the bench frames: {rate:.3f}")
    for similarity_mode in ("mode", "nearest"):
        for n, n_categories, n_calls in [(2000, 50, 20), (200000, 50, 20), (200000, 500, 20)]:
            t0 = time.perf_counter()
            _run(n, n_categories, n_calls, similarity_mode)
            wall = time.perf_counter() - t0
            print(f"mode={similarity_mode:<8} n={n:>7} n_categories={n_categories:>4} n_calls={n_calls:>4} -> {wall * 1000:9.2f} ms")

    # track_fallback_stats overhead check: diagnostic add-on should be near-free (isin() is already computed).
    for n, n_categories, n_calls in [(200000, 500, 20)]:
        t0 = time.perf_counter()
        _run(n, n_categories, n_calls, "mode", track_fallback_stats=False)
        wall_off = time.perf_counter() - t0
        t0 = time.perf_counter()
        _run(n, n_categories, n_calls, "mode", track_fallback_stats=True)
        wall_on = time.perf_counter() - t0
        print(f"track_fallback_stats overhead: off={wall_off * 1000:9.2f} ms on={wall_on * 1000:9.2f} ms n={n} n_categories={n_categories} n_calls={n_calls}")

    for similarity_mode in ("mode", "nearest"):
        profiler = cProfile.Profile()
        profiler.enable()
        _run(200000, 500, 20, similarity_mode)
        profiler.disable()
        buf = StringIO()
        stats = pstats.Stats(profiler, stream=buf).sort_stats("cumulative")
        stats.print_stats(15)
        print(f"--- cProfile similarity_mode={similarity_mode} ---")
        print(buf.getvalue())

    profiler = cProfile.Profile()
    profiler.enable()
    _run(200000, 500, 20, "mode", track_fallback_stats=True)
    profiler.disable()
    buf = StringIO()
    stats = pstats.Stats(profiler, stream=buf).sort_stats("cumulative")
    stats.print_stats(15)
    print("--- cProfile track_fallback_stats=True ---")
    print(buf.getvalue())
