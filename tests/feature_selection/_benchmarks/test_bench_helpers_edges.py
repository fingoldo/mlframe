"""Edge behaviour of the feature-selection benchmark helpers."""

from __future__ import annotations

import os

from mlframe.feature_selection._benchmarks import _aggregate
from mlframe.feature_selection._benchmarks._bench_shared import print_stage_table
from mlframe.feature_selection._benchmarks.bench_perm_pvalue_addone import _addone_env


def test_print_stage_table_zero_total(capsys):
    """A zero total prints the stages instead of dividing by zero."""
    print_stage_table({"prefilter": 0.0}, 0.0)
    assert "prefilter" in capsys.readouterr().out


def test_addone_env_restored():
    """The add-one env var is restored (or removed) after the block."""
    key = "MLFRAME_MRMR_ADDONE_PVALUE"
    os.environ.pop(key, None)
    with _addone_env(True):
        set_inside = os.environ.get(key) == "1"
    assert set_inside
    absent_after = key not in os.environ
    assert absent_after
    os.environ[key] = "0"
    try:
        with _addone_env(True):
            set_inside = os.environ.get(key) == "1"
        restored = os.environ.get(key) == "0"
        assert set_inside
        assert restored
    finally:
        os.environ.pop(key, None)


def test_regression_threshold_has_noise_margin():
    """The default threshold tolerates a 0.98x jitter."""
    assert _aggregate.REGRESSION_THRESHOLD < 0.98


def test_check_versions_reports_missing_capture():
    """A manifest without the captures yields a skip message in the returned warnings."""
    msgs = _aggregate._check_versions({"tag": "zz_none", "git_sha": "0"}, {"tag": "zz_none2", "git_sha": "1"})
    assert msgs
    assert any("skipped" in m or "MANIFEST" in m for m in msgs)
