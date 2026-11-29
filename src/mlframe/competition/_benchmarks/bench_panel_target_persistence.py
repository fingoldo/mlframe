"""cProfile benchmark for ``mlframe.competition.panel_target_persistence``.

COMPETITION/EXPLORATORY USE ONLY -- see ``mlframe.competition`` package docstring.

Run directly: ``python -m mlframe.competition._benchmarks.bench_panel_target_persistence``
"""
from __future__ import annotations

import functools

import numpy as np

from mlframe.competition._benchmarks._cprofile_bench_shared import cprofile_main
from mlframe.competition.panel_target_persistence import (
    check_target_persistence,
    lag_target_within_group,
    lead_target_within_group,
)


def _make_persistent_panel(rng: np.random.Generator, n_groups: int, group_size: int, flip_prob: float = 0.02):
    """Persistent 0/1 series per group: a random start state that flips with probability ``flip_prob`` per step (vectorised, 02-F6)."""
    group_ids = np.repeat(np.arange(n_groups), group_size)
    order = np.tile(np.arange(group_size), n_groups)
    flips = rng.random((n_groups, group_size)) < flip_prob
    flips[:, 0] = False
    start = rng.integers(0, 2, size=(n_groups, 1))
    y = ((start + np.cumsum(flips, axis=1)) % 2).astype(float).ravel()
    return group_ids, order, y


def _setup():
    """Panels built once, outside the profiled window."""
    rng = np.random.default_rng(42)
    return [_make_persistent_panel(rng, n_groups, group_size) for n_groups, group_size in [(500, 10), (2_000, 10), (5_000, 20)]]


def _run_once(panels) -> None:
    for group_ids, order, y in panels:
        check_target_persistence(group_ids, order, y)
        lag_target_within_group(group_ids, order, y)
        lead_target_within_group(group_ids, order, y)


main = functools.partial(cprofile_main, _run_once, _setup)


if __name__ == "__main__":
    main()
