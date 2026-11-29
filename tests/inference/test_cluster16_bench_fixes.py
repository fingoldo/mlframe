"""Regression tests for audit 16-F1..F11: the inference benchmark scripts measure what they claim and fail loudly."""

import os
import runpy
import sys

import numpy as np
import pandas as pd
import pytest

from tests._bench_ast import branch_raises, holds_text, loops_over, parse_script, referenced_names

_BENCH = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "inference", "_benchmarks")


def test_the_cutoff_benchmark_really_takes_the_early_stop_branch():
    """16-F1: with a sleep-cost model and a tight budget the ensemble stops early; a roomy budget makes the harness raise."""
    from mlframe.inference._benchmarks.bench_time_budget_ensemble import _run_cutoff

    used = _run_cutoff(n_models=8, n_rows=10, n_calls=1, cost_s=0.004, budget_s=0.012)
    assert 1 <= used < 8
    with pytest.raises(RuntimeError, match="did not cut"):
        _run_cutoff(n_models=3, n_rows=10, n_calls=1, cost_s=0.0, budget_s=60.0)


def test_the_recursive_forecast_bench_uses_a_real_feature_update():
    """16-F2: the update writes the prediction into the lag column of a new frame."""
    from mlframe.inference._benchmarks.bench_recursive_forecast import _write_prediction_into_lag

    features = pd.DataFrame({"lag_1": [1.0, 2.0]})
    updated = _write_prediction_into_lag(features, np.array([5.0, 6.0]), 0)
    assert updated["lag_1"].tolist() == [5.0, 6.0] and features["lag_1"].tolist() == [1.0, 2.0]


def test_a_missing_shap_is_not_reported_as_success(monkeypatch):
    """16-F3: without shap the bench exits non-zero instead of status 0."""
    monkeypatch.setitem(sys.modules, "shap", None)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(os.path.join(_BENCH, "bench_shap_oof_per_fold.py"), run_name="__main__")
    assert exc.value.code == 2


def test_shap_oof_bench_source_matches_its_documentation():
    """16-F4/F5/F6/F7: no Python write loop in the timed path, an accurate docstring, no unused logger, and a gate on the identity probe."""
    tree = parse_script(os.path.join(_BENCH, "bench_shap_oof_per_fold.py"))
    assert loops_over(tree, "enumerate(te)") == []
    assert not holds_text(tree, "CUDA_VISIBLE_DEVICES") and "importorskip" not in referenced_names(tree)
    assert "logger" not in referenced_names(tree)
    assert branch_raises(tree, "not bit_identical", "SystemExit(1)")


def test_native_gpu_shap_profile_refuses_a_no_op(monkeypatch):
    """16-F8/F9: a None result from the native path is an error, not a timing, and CUDA presence is probed explicitly."""
    from mlframe.inference import native_gpu_shap
    from mlframe.inference._benchmarks import profile_native_gpu_shap as bench

    monkeypatch.setattr(native_gpu_shap, "native_xgboost_gpu_shap_contribs", lambda model, X: None)
    with pytest.raises(RuntimeError, match="no-op"):
        bench.require_cuda_and_native_path(object(), np.zeros((2, 2)))
    assert isinstance(bench.cuda_available(), bool)


def test_logical_constraints_bench_reports_the_backend():
    """16-F10: the timing line names the backend the shape dispatches to."""
    from mlframe.inference._benchmarks.bench_logical_constraints import hard_backend

    assert hard_backend(1_000, 10, 3) in {"numpy", "njit_single", "njit_parallel", "cupy"}


def test_profile_block_prints_the_header_and_the_table(capsys):
    """16-F11: the shared helper prints the header and a stats table for the profiled body."""
    from mlframe.inference._benchmarks._profiling import profile_block

    with profile_block(5, header="--- hdr ---"):
        sum(range(1000))
    out = capsys.readouterr().out
    assert out.startswith("--- hdr ---") and "function calls" in out
