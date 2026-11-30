"""Regression tests for audit 2026-11-30 findings 10-F3, 10-F4, 10-F5 and 12-F1 (p2-batch-06): fs_hybrid bench scripts and the time-ordered splitter."""

import importlib
import logging
import os
import sys

import numpy as np
import pandas as pd
import pytest

_HERE = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "feature_selection", "_benchmarks", "fs_hybrid")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def test_10f3_flip_verdict_uses_student_t_bound():
    """10-F3: with 5 deltas the lower bound uses t(4)=2.78, not 1.96, so a borderline set no longer passes."""
    mod = importlib.import_module("round3_realdata_bench")
    d = np.array([0.0, -0.0025, -0.0005, -0.0030, -0.0020])
    mean = d.mean()
    se = d.std(ddof=1) / np.sqrt(5)
    assert mean - 1.96 * se >= -0.003 > mean - 2.776 * se
    assert mod.flip_verdict(d)[0] is False


def test_10f4_run_dataset_reraises_oom_for_retry(monkeypatch):
    """10-F4: an OOM during a strategy propagates when reraise_oom is set (so load_with_retry can halve budgets); otherwise it is a FAILED row."""
    mod = importlib.import_module("round4_broad_realdata_bench")

    def boom(*a, **k):
        """Simulate an allocation failure."""
        raise MemoryError("Unable to allocate 1 GiB")

    monkeypatch.setattr(mod, "eval_strategy", boom)
    monkeypatch.setattr(mod, "STRATEGIES", {"s": lambda: None})
    X = pd.DataFrame(np.random.default_rng(0).standard_normal((40, 3)))
    y = pd.Series([0, 1] * 20)
    with pytest.raises(MemoryError):
        mod.run_dataset("d", X, y, "n", reraise_oom=True)
    rows = mod.run_dataset("d", X, y, "n")
    assert rows[0]["n"] == -1 and "MemoryError" in rows[0]["error"]


def test_10f5_broad_bench_imputes_with_median_not_zero():
    """10-F5: _clean_xy drops mostly-missing columns and median-imputes, instead of a 0.0 fill."""
    mod = importlib.import_module("round4_broad_realdata_bench")

    class B:
        """Minimal bundle."""

    b = B()
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(100.0, 1.0, 50), "b": rng.normal(0, 1, 50), "sparse": np.nan})
    df.loc[3, "a"] = np.nan
    b.data = df
    b.target = np.array([0, 1] * 25)
    X, _y, _capped = mod._clean_xy(b, "t", 10)
    assert X.shape[1] == 2
    assert float(X.iloc[3].max()) > 50.0


def test_12f1_timestamp_split_warns_on_group_length_mismatch(caplog):
    """12-F1: bound groups of the wrong length warn instead of silently dropping group isolation."""
    from mlframe.feature_selection._cv_splitters import TimestampOrderedSplit

    ts = np.arange(40)
    sp = TimestampOrderedSplit(n_splits=3, timestamps=ts, groups=np.arange(40) % 5)
    with caplog.at_level(logging.WARNING):
        list(sp.split(np.zeros((30, 1))))
    assert any("bound groups" in r.getMessage() for r in caplog.records)
