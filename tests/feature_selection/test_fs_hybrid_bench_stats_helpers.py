"""Behavioural pins for the fs_hybrid benchmark helpers: integer bin codes, HDI, control verdicts and cell-store aliasing."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection._benchmarks.fs_hybrid._arms import _integer_bins
from mlframe.feature_selection._benchmarks.fs_hybrid._bayes import _hdi_from_grid
from mlframe.feature_selection._benchmarks.fs_hybrid._cell_store import JsonlCellStore
from mlframe.feature_selection._benchmarks.fs_hybrid._control_adjusted import controls_that_beat_the_null


def test_integer_bins_few_unique_values_keep_missing_inside_the_code_range() -> None:
    """With exactly n_bins distinct values, NaN and inf rows must not get code n_bins (outside 0..n_bins-1)."""
    v = np.array([1.0, 2.0, 3.0, 4.0, np.nan, np.inf, 2.0])
    codes = _integer_bins(v, 4)
    assert codes.max() == 3
    assert codes[4] == 0 and codes[5] == 0
    assert codes[:4].tolist() == [0, 1, 2, 3]


def test_hdi_is_narrower_than_equal_tailed_interval_for_a_skewed_density() -> None:
    """A density piled up at zero has an HDI that starts at the mode, not at the 2.5% quantile."""
    grid = np.linspace(0.0, 10.0, 1001)
    density = np.exp(-grid)
    lo, hi = _hdi_from_grid(grid, density, 0.95)
    assert lo == 0.0
    assert 2.9 < hi < 3.1


def _cell(arm: str, seed: int, value: float) -> dict:
    """One ok cell record carrying a roc_auc for model m at K label k."""
    return {"status": "ok", "arm": arm, "scenario": "bed", "dataset_seed": seed, "cv_seed": 0, "scores": {"k": {"models": {"m": {"roc_auc": value}}}}}


def test_a_control_with_a_tiny_noisy_positive_mean_does_not_beat_the_null() -> None:
    """Mean delta +0.0003 with sd 0.01 over six seeds is noise; only a significant positive control is listed."""
    noise = [0.01, -0.01, 0.012, -0.011, 0.009, -0.0087]
    recs = []
    for s in range(6):
        recs.append(_cell("all-features", s, 0.5))
        recs.append(_cell("variance-sort", s, 0.5 + noise[s]))
        recs.append(_cell("random-5", s, 0.6 + 0.001 * s))
    hits = controls_that_beat_the_null(recs, model="m", k_label="k")
    assert [h[1] for h in hits] == ["random-5"]


def test_load_returns_copies_that_do_not_corrupt_the_cached_parse(tmp_path) -> None:
    """Mutating a nested value of a loaded record must not change what the next load returns."""
    store = JsonlCellStore(tmp_path / "cells.jsonl")
    store.append({"cell_key": "a", "scores": {"k": 1}})
    first = store.load()
    first[0]["scores"]["k"] = 99
    assert store.load()[0]["scores"]["k"] == 1
