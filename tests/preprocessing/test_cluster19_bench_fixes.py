"""Regression tests for audit 19-F1..F9: the preprocessing benchmark scripts exercise what they time."""

import os

import numpy as np

_BENCH = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "preprocessing", "_benchmarks")


def _text(name):
    """Source of one bench script."""
    return open(os.path.join(_BENCH, name), encoding="utf-8").read()


def test_unseen_imputer_bench_hits_the_fallback_branch():
    """19-F1: the test frame holds categories the train frame never saw, so the fallback rate is positive."""
    from mlframe.preprocessing._benchmarks.bench_unseen_category_imputer import fallback_rate

    assert fallback_rate(n=2000, n_categories=20) > 0.0


def test_nunique_bench_measures_the_shipped_function():
    """19-F3/F4: no private copy of the fast path; check74 and the bench share one OLD reference."""
    from mlframe.preprocessing._benchmarks.bench_nunique74 import get_nunique_new
    from mlframe.preprocessing._benchmarks._nunique_bench_shared import get_nunique_old

    a = np.array([0.0, 1.0, 1.0, 2.0, np.nan, 3.0])
    assert get_nunique_new(a, ()) == get_nunique_old(a, skip_vals=()) == 4  # empty skip tuple: no skip, as in production
    assert "_count_distinct_float" not in _text("bench_nunique74.py")
    assert "_nunique_bench_shared import get_nunique_old as OLD" in _text("check74.py")


def test_sibling_order_is_independent_of_the_group_id():
    """19-F5: the order column is the within-group position, not a copy of the group id."""
    from mlframe.preprocessing._benchmarks.bench_sibling_group_cold_start_fill import _make_frame

    df = _make_frame(10, 4)
    assert not np.array_equal(df["order"].to_numpy(), df["group"].to_numpy())
    assert df["order"].max() == 3


def test_nanminmax_bench_is_seeded():
    """19-F6: no unseeded global np.random in the crossover bench."""
    assert "np.random.rand(" not in _text("bench_nanminmax_serial_gate.py")


def test_shared_column_generator_replaces_the_copies():
    """19-F7/F8/F9: one generator for the five-column frame, an honest e2e docstring, no int-as-bool verbose."""
    from mlframe.preprocessing._benchmarks._nunique_bench_shared import make_nunique_columns

    cols = make_nunique_columns(100, seed=0)
    assert list(cols) == ["cont", "cont2", "frac", "intlike", "wide"]
    for name in ("bench_e2e74.py", "bench_paired74.py", "prof74.py"):
        assert "make_nunique_columns" in _text(name)
    assert "old|new" not in _text("bench_e2e74.py").split('"""')[1].replace("OLD/NEW comparison", "")
    assert "verbose=False" in _text("bench_rareval_merge_iter101.py") and "13.5x" in _text("bench_rareval_merge_iter101.py") and "NOT reproducible" in _text("bench_rareval_merge_iter101.py")
