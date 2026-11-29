"""Regression tests for audit 19-F1..F9: the preprocessing benchmark scripts exercise what they time."""

import ast
import os

import numpy as np

from tests._bench_ast import calls_to, find_calls, holds_text, imported_modules, imported_names, keyword_values, parse_script, referenced_names

_BENCH = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "preprocessing", "_benchmarks")


def _tree(name):
    """Parse tree of one bench script."""
    return parse_script(os.path.join(_BENCH, name))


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
    assert "_count_distinct_float" not in referenced_names(_tree("bench_nunique74.py"))
    check74 = _tree("check74.py")
    assert "mlframe.preprocessing._benchmarks._nunique_bench_shared.get_nunique_old" in imported_modules(check74) and "OLD" in imported_names(check74)


def test_sibling_order_is_independent_of_the_group_id():
    """19-F5: the order column is the within-group position, not a copy of the group id."""
    from mlframe.preprocessing._benchmarks.bench_sibling_group_cold_start_fill import _make_frame

    df = _make_frame(10, 4)
    assert not np.array_equal(df["order"].to_numpy(), df["group"].to_numpy())
    assert df["order"].max() == 3


def test_nanminmax_bench_is_seeded():
    """19-F6: no unseeded global np.random in the crossover bench."""
    assert find_calls(_tree("bench_nanminmax_serial_gate.py"), "np.random.rand") == []


def test_shared_column_generator_replaces_the_copies():
    """19-F7/F8/F9: one generator for the five-column frame, an honest e2e docstring, no int-as-bool verbose."""
    from mlframe.preprocessing._benchmarks._nunique_bench_shared import make_nunique_columns

    cols = make_nunique_columns(100, seed=0)
    assert list(cols) == ["cont", "cont2", "frac", "intlike", "wide"]
    for name in ("bench_e2e74.py", "bench_paired74.py", "prof74.py"):
        assert "make_nunique_columns" in referenced_names(_tree(name))
    assert "old|new" not in (ast.get_docstring(_tree("bench_e2e74.py")) or "").replace("OLD/NEW comparison", "")
    rareval = _tree("bench_rareval_merge_iter101.py")
    assert any(keyword_values(c).get("verbose") is False for c in calls_to(rareval, "analyse_and_clean_features"))
    assert holds_text(rareval, "13.5x") and holds_text(rareval, "NOT reproducible")
