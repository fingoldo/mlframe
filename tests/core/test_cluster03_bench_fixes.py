"""Regression tests for audit 03-F1..F6: the core benchmark scripts verify results and expose their options."""

import ast
import os

import numpy as np
import pytest

from tests._bench_ast import calls_to, find_calls, keyword_uses, membership_tests, parse_script, referenced_names

_BENCH = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "core", "_benchmarks")


def test_recency_bench_runners_return_checked_weights():
    """03-F6: the runners return the weights and a wrong result is rejected."""
    from mlframe.core._benchmarks.bench_recency_step_weight import _run, _run_smooth, _run_tiers, check_weights

    for fn in (_run, _run_tiers, _run_smooth):
        check_weights(fn(5_000, 1))
    with pytest.raises(AssertionError):
        check_weights(np.array([2.0, 1.0]))
    with pytest.raises(AssertionError):
        check_weights(np.array([1.0, np.nan]))


def test_profile_section_is_not_rerun_at_10m():
    """03-F1: the cProfile section uses 1M rows."""
    tree = parse_script(os.path.join(_BENCH, "bench_recency_step_weight.py"))
    literal_sizes = {tuple(a.value for a in c.args) for c in calls_to(tree, "fn") if len(c.args) == 2 and all(isinstance(a, ast.Constant) for a in c.args)}
    assert literal_sizes == {(1_000_000, 500)}


def test_robust_location_bench_parallel_flag_and_identity_check():
    """03-F2/F4/F5: ``--parallel`` replaces the env var, the prange result is compared, and the redundant weight keyword is gone."""
    tree = parse_script(os.path.join(_BENCH, "profile_robust_location.py"))
    assert len(membership_tests(tree, "--parallel", "sys.argv")) == 1 and "__import__" not in referenced_names(tree)
    assert len(find_calls(tree, "np.allclose", arg_contains=(0, "s_result"))) == 1
    assert keyword_uses(tree, "weight", "meshalkin") == []
