"""Shared helpers for the votenrank/_benchmarks/ family: small utilities independently duplicated
across those scripts, consolidated here so a fix can't silently drift out of sync across copies.
Each benchmark script stays independently runnable via `python -m mlframe.votenrank._benchmarks.bench_...`.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root-mean-squared error between ``y_true`` and ``y_pred``."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic sigmoid, elementwise (moved here from the package-root copy, 42-F11)."""
    return np.asarray(1.0 / (1.0 + np.exp(-z)))



@contextmanager
def profile_block(n_stats: int = 15, header: Optional[str] = None) -> Iterator[object]:
    """Profile the ``with`` body with cProfile and print the top ``n_stats`` rows by cumulative time on exit (after ``header``, when given).

    One copy of the cProfile/pstats/StringIO print block the bench scripts used to repeat (42-F12).
    """
    import cProfile
    import pstats
    from io import StringIO

    profiler = cProfile.Profile()
    profiler.enable()
    try:
        yield profiler
    finally:
        profiler.disable()
        buf = StringIO()
        pstats.Stats(profiler, stream=buf).sort_stats("cumulative").print_stats(n_stats)
        if header:
            print(header)
        print(buf.getvalue())
