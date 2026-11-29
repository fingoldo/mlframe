"""12-F53 / 12-F54: the round-3 benches correct the product gate for multiplicity, reuse fitted selectors and time the arms they run."""

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests._bench_ast import find_calls, parse_script, subscripts

_FS_HYBRID = Path(__file__).resolve().parents[2] / "src/mlframe/feature_selection/_benchmarks/fs_hybrid"


@pytest.fixture(scope="module")
def rfecv_bench():
    """Import the round-3 RFECV bench with its sibling modules on the path."""
    sys.path.insert(0, str(_FS_HYBRID))
    try:
        import round3_rfecv_bench
    finally:
        sys.path.remove(str(_FS_HYBRID))
    return round3_rfecv_bench


def test_survivor_fe_bar_is_multiplicity_corrected(rfecv_bench, monkeypatch):
    """A product that clears a plain 1-SE bar but not the Bonferroni bar is rejected."""
    base = np.array([0.69, 0.70, 0.71])
    scores = iter([base] + [np.array([0.706] * 3)] * 100)
    monkeypatch.setattr(rfecv_bench, "cross_val_score", lambda *a, **k: next(scores))
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] > 0).astype(int))
    assert rfecv_bench.survivor_fe(X, y, list("abcd"), list("abcd"), k=4) == {}


@pytest.mark.parametrize("name", ["round3_rfecv_bench.py", "round3_shap_levers_bench.py"])
def test_no_hard_coded_zero_fit_time_for_arms_that_fit(name):
    """No row of these benches hard-codes ``fit_s=0.0`` any more."""
    tree = ast.parse((_FS_HYBRID / name).read_text(encoding="utf-8"))
    zeros = [kw for node in ast.walk(tree) if isinstance(node, ast.Call) for kw in node.keywords if kw.arg == "fit_s" and isinstance(kw.value, ast.Constant) and kw.value.value == 0.0]
    assert zeros == []


def test_shap_bench_reuses_the_tol_fit_for_the_prefilter_diagnostic():
    """The prefilter diagnostic reads the stored tol_0.02 selector instead of building and fitting another one."""
    tree = parse_script(_FS_HYBRID / "round3_shap_levers_bench.py")
    assert subscripts(tree, "fitted_by_tol", "0.02") and find_calls(tree, "s.fit", args=["Xtr", "ytr"]) == []
