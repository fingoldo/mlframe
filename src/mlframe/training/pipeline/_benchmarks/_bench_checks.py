"""Shared sanity check for the composite-FE cProfile harnesses: a step that failed (and swallowed its error) must not be profiled as a fast no-op."""
from __future__ import annotations


def assert_columns_added(result: tuple, n_cols_before: int, step: str) -> None:
    """Raise when the train frame returned by an ``apply_*_composite_fe`` call gained no columns over ``n_cols_before``."""
    n_after = int(result[0].shape[1])
    if n_after <= n_cols_before:
        raise RuntimeError(f"{step}: no columns were added ({n_cols_before} -> {n_after}); the step failed or was disabled, so the timings are meaningless.")
