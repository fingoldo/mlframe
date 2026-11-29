"""Regression tests for audit 03-F1..F6: the core benchmark scripts verify results and expose their options."""

import os

import numpy as np
import pytest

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
    text = open(os.path.join(_BENCH, "bench_recency_step_weight.py"), encoding="utf-8").read()
    assert "fn(1_000_000, 500)" in text and "fn(10000000, 500)" not in text


def test_robust_location_bench_parallel_flag_and_identity_check():
    """03-F2/F4/F5: ``--parallel`` replaces the env var, the prange result is compared, and the redundant weight keyword is gone."""
    text = open(os.path.join(_BENCH, "profile_robust_location.py"), encoding="utf-8").read()
    assert '"--parallel" in sys.argv' in text and 'PARALLEL" in __import__' not in text
    assert "np.allclose(np.asarray(s_result" in text and 'weight="meshalkin"' not in text
