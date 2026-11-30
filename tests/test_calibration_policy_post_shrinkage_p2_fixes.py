"""Regression tests for the p2-batch-01 audit findings 01-F1..01-F15 (calibration policy/post/shrinkage/constraints, scan and cache-deps helpers)."""

import contextlib
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mlframe.calibration import _post_train_calibrators as ptc
from mlframe.calibration.confidence_shrinkage import apply_confidence_shrinkage
from mlframe.calibration.group_zero_sum_constraint import apply_group_zero_sum_constraint
from mlframe.calibration.policy import _ece_score, pick_best_calibrator
from mlframe.calibration.smoothed_override_backtest import ConfidenceBucket, _safe_threshold_from, backtest_override
from mlframe.calibration.threshold_optimizer import apply_decision_threshold


def test_f1_float32_labels_with_nan_match_float64() -> None:
    """01-F1: NaN labels in float32 are skipped like in float64, not cast to int64 garbage."""
    p = np.array([0.1, 0.8, 0.3, 0.9, 0.5, 0.7, 0.2])
    y64 = np.array([0, 1, 0, 1, np.nan, 1, 0], dtype=np.float64)
    assert float(_ece_score(y64.astype(np.float32), p)) == pytest.approx(float(_ece_score(y64, p)))
    assert float(_ece_score(y64.astype(np.float32), p)) < 1.0


def test_f2_rare_class_inner_cv_does_not_crash() -> None:
    """01-F2: a single-class held-out inner fold is skipped instead of raising out of pick_best_calibrator."""
    rng = np.random.default_rng(0)
    y = np.zeros(60, dtype=np.int64)
    y[[3, 20, 41]] = 1
    p = np.clip(rng.uniform(0.0, 0.3, 60) + 0.4 * y, 0.01, 0.99)
    res = pick_best_calibrator(None, None, p, y, n_bootstrap=20)
    assert "chosen" in res


def test_f3_calibrated_classifier_cv_returns_probabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    """01-F3: the zoo's sklearn CalibratedClassifierCV entries transform via predict_proba, not hard predict labels."""
    from mlframe.calibration.post import get_postcalibrators

    for third_party in ("netcal.binning", "netcal.scaling", "pycalib.models"):  # keep only the sklearn entries (third-party ones may not build here)
        monkeypatch.setitem(sys.modules, third_party, None)
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p1 = np.clip(0.3 * y + rng.uniform(0.1, 0.6, 300), 0.01, 0.99)
    probs = np.column_stack([1 - p1, p1])
    entries = [c for c in get_postcalibrators(y, 10) if c.name == "CalibratedClassifierCV"]
    assert len(entries) == 2
    for entry in entries:
        entry.calibrator.fit(probs, y)
        out = entry.calibrator.postcalibrate_probs(probs)
        assert np.unique(out).size > 2


def test_f4_low_cardinality_probs_are_not_flagged_as_reuse() -> None:
    """01-F4: rounded probabilities of two independent splits share row values by construction and must not look like reuse."""
    from mlframe.calibration.post import _values_overlap_fraction

    rng = np.random.default_rng(2)
    a = np.round(rng.uniform(0, 1, (400, 1)), 1)
    b = np.round(rng.uniform(0, 1, (400, 1)), 1)
    assert _values_overlap_fraction(np.hstack([a, 1 - a]), np.hstack([b, 1 - b])) < 0.9
    c = rng.uniform(0, 1, (400, 2))
    assert _values_overlap_fraction(c, c[::-1]) == 1.0


def test_f5_default_range_indexes_do_not_trip_the_index_guard() -> None:
    """01-F5: two disjoint splits each carrying a default RangeIndex are not reported as overlapping rows."""
    tt = pd.Series([0, 1, 0, 1])
    ptc._check_index_overlap("m", tt, pd.Series([1, 0, 1, 0]).index, 0.9, 0.5)
    with pytest.raises(ValueError):
        ptc._check_index_overlap("m", pd.Series([0, 1], index=[5, 6]), pd.Index([5, 6]), 0.9, 0.5)


def test_f6_each_model_is_compared_with_its_own_calib_array(monkeypatch: pytest.MonkeyPatch) -> None:
    """01-F6: M models cost M overlap computations (own calib array vs own test_probs), not M x M."""
    import mlframe.calibration.post as post

    calls: list = []
    monkeypatch.setattr(post, "_values_overlap_fraction", lambda a, b, *args, **kw: calls.append(1) or 0.0)

    class _M:
        """Model stub with test probabilities only."""

        test_probs = np.zeros((3, 2))
        test_target = None

    models = {f"m{i}": _M() for i in range(4)}
    ptc._guard_calib_test_overlap(models, np.zeros(3), None, 0.9, 0.5, [np.ones((3, 2))] * 4)
    assert len(calls) == 4


def test_f7_parallel_kernels_run_under_the_entry_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """01-F7: the KTC tuner's parallel timing and the foreground dispatchers enter the numba parallel region under parallel_kernel_entry."""
    from mlframe.calibration import _ktc_dispatch, ensembling

    if not ensembling._NUMBA_AVAILABLE:
        pytest.skip("numba not available")
    entries = {"n": 0}

    @contextlib.contextmanager
    def fake_guard():
        """Count guarded entries."""
        entries["n"] += 1
        yield

    monkeypatch.setattr(_ktc_dispatch, "parallel_kernel_entry", fake_guard)
    monkeypatch.setattr(ensembling, "parallel_kernel_entry", fake_guard)
    monkeypatch.setattr(_ktc_dispatch, "measure_backend", lambda fn, *a, **k: (fn(), 1.0)[1])
    _ktc_dispatch._make_tuner(50, 3)()
    assert entries["n"] >= 1
    before = entries["n"]
    monkeypatch.setattr("mlframe.calibration._ktc_dispatch.choose_odds_combine_backend", lambda n, k, fallback: "njit_parallel")
    p = np.random.default_rng(0).uniform(0.1, 0.9, (30, 3))
    ensembling._dispatch(p, 1e-7)
    ensembling._dispatch_weighted(p, np.ones(3), 1e-7)
    assert entries["n"] == before + 2


def test_f8_nan_segment_ids_get_the_missing_segment_weight() -> None:
    """01-F8: rows whose segment id is NaN are fully shrunk deterministically, not left with uninitialised weights."""
    pred = {"a": np.full(6, 0.9)}
    seg = {"a": np.array([1, 1, np.nan, np.nan, 2, 2])}
    outs = [apply_confidence_shrinkage(pred, {"a": {1.0: 2.0, 2.0: 3.0}}, neutral_value=0.5, min_confidence=1.0, segments=seg)["a"] for _ in range(4)]
    for o in outs:
        assert o[2] == 0.5 and o[3] == 0.5
        np.testing.assert_array_equal(o, outs[0])


def test_f9_no_signal_confidence_is_fully_shrunk() -> None:
    """01-F9: a confidence at min_confidence shrinks to neutral even when it is also the observed maximum."""
    out = apply_confidence_shrinkage({"a": np.array([0.9, 0.1])}, {"a": 1.0}, neutral_value=0.5)
    np.testing.assert_allclose(out["a"], [0.5, 0.5])
    seg = apply_confidence_shrinkage({"a": np.array([0.9, 0.1])}, {"a": {1: 1.0}}, neutral_value=0.5, segments={"a": np.array([1, 1])})
    np.testing.assert_allclose(seg["a"], [0.5, 0.5])


def test_f10_nan_group_rows_fall_back_to_the_global_threshold() -> None:
    """01-F10: rows with a NaN group label use the global threshold instead of uninitialised memory."""
    out = apply_decision_threshold(
        np.array([0.9, 0.1, 0.8, 0.2, 0.7]), 0.5, groups=np.array([1, 1, np.nan, np.nan, 2.0]), group_thresholds={1.0: 0.5, 2.0: 0.5}
    )
    assert out.tolist() == [1, 0, 1, 0, 1]


def test_f11_nan_prediction_does_not_poison_its_group() -> None:
    """01-F11: a NaN prediction stays NaN but the rest of the group is still corrected."""
    out = apply_group_zero_sum_constraint(np.array([1.0, np.nan, 3.0, 4.0]), np.array([0, 0, 1, 1]))
    assert out[0] == 0.0 and np.isnan(out[1])
    np.testing.assert_allclose(out[2:], [-0.5, 0.5])


def test_f12_no_safe_bucket_means_no_override() -> None:
    """01-F12: when no bucket benefits from blending the threshold selects no row, even rows with confidence exactly 1.0."""
    bad = [ConfidenceBucket(conf_lo=0.5, conf_hi=1.0, n=10, mae_model=0.1, mae_blend=0.3)]
    assert _safe_threshold_from(bad) == float("inf")
    rng = np.random.default_rng(3)
    n = 400
    y = rng.normal(size=n)
    model = y + rng.normal(scale=0.1, size=n)
    override = y + rng.normal(scale=1.0, size=n)
    conf = np.where(rng.uniform(size=n) < 0.3, 1.0, rng.uniform(0.0, 0.9, n))
    res = backtest_override(y, model, override, conf)
    assert res.mae_blend_safe <= res.mae_model_overall + 1e-12 or res.safe_threshold < 1.0


def test_f13_reachable_kernels_is_independent_of_traversal_order(tmp_path: Path) -> None:
    """01-F13: a node first reached through a long chain is re-expanded when a shorter chain reaches it with more depth budget."""
    from mlframe._nested_parallel_scan import Package

    (tmp_path / "m.py").write_text(
        "from numba import njit\n@njit(parallel=True)\ndef kern(a):\n    return a\ndef y(a):\n    return kern(a)\ndef x(a):\n    return y(a)\n"
        "def a4(a):\n    return x(a)\ndef a3(a):\n    return a4(a)\ndef a2(a):\n    return a3(a)\ndef a1(a):\n    return a2(a)\n"
        "def b(a):\n    return x(a)\ndef entry(a):\n    return a1(a) + b(a)\n",
        encoding="utf-8",
    )
    pkg = Package(tmp_path)
    path = tmp_path / "m.py"
    pkg.calls[(path, "entry")] = ["a1", "b"]  # long chain first: the order that used to hide the kernel
    assert "kern" in pkg.reachable_kernels(path, "entry")


def test_f14_aliased_and_indented_jit_decorators_are_recorded(tmp_path: Path) -> None:
    """01-F14: kernels decorated through an underscore alias or defined under an indented block count as jit names."""
    from mlframe import _numba_cache_deps as deps

    f = tmp_path / "k.py"
    f.write_text(
        "from numba import njit as _njit\n@_njit(cache=True)\ndef k1(a):\n    return a\nif True:\n    @njit\n    def k2(a):\n        return a\n",
        encoding="utf-8",
    )
    facts = deps._facts(str(f))
    assert facts is not None and {"k1", "k2"} <= set(facts.jit_names)


def test_f15_shared_ktc_cache_warns_on_non_import_errors(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """01-F15: a non-ImportError raised while importing the FS package is warned about (throttled), not swallowed at DEBUG."""
    import builtins

    from mlframe import _ktc_dispatch_shared as shared
    from mlframe.utils.log_throttle import reset_throttle_counts

    reset_throttle_counts()
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        """Fail the FS package import with a CUDA-style runtime error."""
        if name == "mlframe.feature_selection.filters":
            raise RuntimeError("cuda device fault")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with caplog.at_level(logging.WARNING, logger=shared.logger.name):
        assert shared.get_ktc_cache() is None
    assert any("cuda device fault" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)
