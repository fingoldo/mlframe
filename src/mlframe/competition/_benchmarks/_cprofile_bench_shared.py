"""Shared cProfile-harness used by the ``bench_*.py`` scripts in this directory: one copy of the profiling boilerplate, so a fix cannot
drift between scripts (audits 02-F2, 02-F3, 02-F5). Each benchmark script stays independently runnable from this ``_benchmarks/`` directory.
"""
from __future__ import annotations

import cProfile
import pstats
import time
from io import StringIO
from typing import Any, Callable, Optional

SORT_KEY = "cumulative"  # one sort key for every script (02-F5)


def profile_report(fn: Callable[[], Any], top: int = 30) -> None:
    """Profile one call of ``fn`` and print the top ``top`` rows sorted by cumulative time."""
    profiler = cProfile.Profile()
    profiler.enable()
    fn()
    profiler.disable()
    buf = StringIO()
    pstats.Stats(profiler, stream=buf).sort_stats(SORT_KEY).print_stats(top)
    print(buf.getvalue())


def cprofile_main(run_once: Callable[..., None], setup: Optional[Callable[[], Any]] = None) -> None:
    """Profile ``run_once`` and print wall time + top-30 cumulative stats.

    ``setup`` (when given) builds the inputs OUTSIDE the profiled window and ``run_once(inputs)`` receives them, so the table shows the function under
    test and not the data synthesis (02-F2).
    """
    inputs = setup() if setup is not None else None
    call = (lambda: run_once(inputs)) if setup is not None else run_once
    # Wall time comes from an un-profiled call: the profiled run carries cProfile's instrumentation overhead (audit 02-F1).
    t0 = time.perf_counter()
    call()
    wall = time.perf_counter() - t0
    print(f"wall time: {wall:.4f}s")
    profile_report(call)
