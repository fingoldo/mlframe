"""12-F52: the R3-4 stability re-rank is a CV-checked equal-N swap that is only kept when the CV AUC improves."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_FS_HYBRID = Path(__file__).resolve().parents[2] / "src/mlframe/feature_selection/_benchmarks/fs_hybrid"


@pytest.fixture(scope="module")
def bench():
    """Import the bench with its sibling modules on the path."""
    sys.path.insert(0, str(_FS_HYBRID))
    try:
        import round3_rfecv_levers_bench
    finally:
        sys.path.remove(str(_FS_HYBRID))
    return round3_rfecv_levers_bench


def _data():
    """A frame of five columns and a target."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 5)), columns=list("abcde"))
    return X, pd.Series((X["a"] > 0).astype(int))


def test_swap_kept_only_when_cv_improves(bench, monkeypatch):
    """The same swap is returned when its CV AUC is higher and rejected when lower."""
    X, y = _data()
    freq = Counter({"a": 10, "b": 1, "c": 9, "d": 8})  # selected a, b; b is rare, c/d are frequent but dropped
    scores = iter([0.9, 0.7])  # swapped, original
    monkeypatch.setattr(bench, "cross_val_score", lambda *a, **k: np.array([next(scores)] * 3))
    assert set(bench.stability_swap(X, y, ["a", "b"], freq)) == {"a", "c"}
    scores = iter([0.6, 0.7])
    monkeypatch.setattr(bench, "cross_val_score", lambda *a, **k: np.array([next(scores)] * 3))
    assert bench.stability_swap(X, y, ["a", "b"], freq) == ["a", "b"]
