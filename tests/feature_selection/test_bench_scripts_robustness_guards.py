"""Robustness guards of the benchmark helpers: the defaults loader, the null-threshold booster and the BorutaShap auto probe."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from mlframe.feature_selection._benchmarks.fit_null_threshold_booster import fit
from mlframe.feature_selection._benchmarks.gen_default_tuning import load_existing_defaults


def test_load_existing_defaults_survives_non_utf8_bytes(tmp_path) -> None:
    """A Windows-1252 rewrite of the defaults file regenerates from an empty skeleton instead of raising UnicodeDecodeError."""
    path = tmp_path / "defaults.json"
    path.write_bytes(b'{"kernels": {"\xe9": {}}}')
    doc = load_existing_defaults(str(path))
    assert doc["kernels"] == {}


def test_booster_fit_rejects_a_table_with_a_single_row_count(tmp_path) -> None:
    """With one distinct n the held-out split would be everything and the training set empty: raise a clear error."""
    entries = {
        str(i): {"n": 1000, "bins": 8, "entropy": 0.5 + 0.01 * i, "candidates": 10 + i, "prior": [0.5, 0.5], "threshold": 0.01 + 0.001 * i} for i in range(5)
    }
    table = tmp_path / "t.json"
    table.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    with pytest.raises(ValueError, match="single distinct n"):
        fit(table, None)


def test_auto_probe_failure_is_logged_at_warning(caplog, monkeypatch) -> None:
    """When the probe forest cannot be fitted the failure must surface at WARNING, not debug, and the signals stay neutral."""
    from mlframe.feature_selection.boruta_shap import _auto_dispatch

    def _boom(self, X, y):
        """Stand-in fit that always fails."""
        raise ValueError("degenerate probe")

    monkeypatch.setattr(_auto_dispatch.RandomForestClassifier, "fit", _boom)
    X = np.random.default_rng(0).normal(size=(60, 3))
    y = np.arange(60) % 2
    with caplog.at_level(logging.WARNING):
        sig = _auto_dispatch._probe_signals(X, y, True, 0)
    assert sig["probe_ok"] is False
    assert any(r.levelno == logging.WARNING and "auto-probe" in r.getMessage() for r in caplog.records)
