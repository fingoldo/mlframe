"""The null-MI floor must survive a table whose largest pool is one candidate."""

from __future__ import annotations

from mlframe.feature_selection.filters import _null_mi_threshold as nm


def _entry(candidates: int, threshold: float) -> dict:
    """One table entry at a fixed fingerprint."""
    return {"n": 1000, "bins": 10, "entropy": 0.69, "candidates": candidates, "threshold": threshold}


def test_one_candidate_table_does_not_divide_by_zero(monkeypatch):
    """With only a ``candidates = 1`` entry a bigger pool returns the entry's floor unscaled instead of raising ZeroDivisionError."""
    monkeypatch.setattr(nm, "_entries", lambda: (_entry(1, 0.01),))
    assert nm.null_mi_threshold(1000, 10, 0.69, 50) == 0.01


def test_beyond_grid_still_rescales_by_log_ratio(monkeypatch):
    """A table with a real largest pool keeps the ln N rescale."""
    monkeypatch.setattr(nm, "_entries", lambda: (_entry(10, 0.02),))
    scaled = nm.null_mi_threshold(1000, 10, 0.69, 100)
    assert scaled is not None
    assert abs(scaled - 0.04) < 1e-12
