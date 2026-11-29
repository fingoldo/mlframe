"""Shared cProfile printing for the inference benchmark scripts (one copy instead of five, audit 16-F11)."""
from __future__ import annotations

import cProfile
import pstats
from contextlib import contextmanager
from io import StringIO
from typing import Iterator, Optional


def format_stats(profiler: cProfile.Profile, n_stats: int = 20, sort: str = "cumulative") -> str:
    """Return the ``n_stats`` heaviest rows of ``profiler`` as text, sorted by ``sort``."""
    buf = StringIO()
    pstats.Stats(profiler, stream=buf).sort_stats(sort).print_stats(n_stats)
    return buf.getvalue()


@contextmanager
def profile_block(n_stats: int = 20, header: Optional[str] = None) -> Iterator[cProfile.Profile]:
    """Profile the ``with`` body and print the stats table (after ``header``, when given) on exit."""
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        yield profiler
    finally:
        profiler.disable()
        if header:
            print(header)
        print(format_stats(profiler, n_stats))
