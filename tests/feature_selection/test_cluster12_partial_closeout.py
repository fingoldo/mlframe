"""Cluster 12 close-out of PARTIAL rows 12-F79, 12-F87, 12-F92, 12-F94 (audit 2026-11-20)."""

import importlib
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "feature_selection", "_benchmarks", "fs_hybrid")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def test_campaign_summary_counts_cells_without_a_holdout_score(capsys):
    """12-F79: a variant whose downstream fit failed shows how many cells are absent from its holdout W/T/L."""
    from mlframe.feature_selection._benchmarks.fs_quality._bench_shared import print_campaign_summary

    def row(variant, seed, hold):
        """One campaign cell."""
        return dict(variant=variant, scenario="s", n=100, p=10, seed=seed, precision=0.5, recall=0.5, holdout_score=hold, n_selected=3)

    rows = [row("default", 0, 0.8), row("default", 1, 0.8), row("alt", 0, 0.9), row("alt", 1, None)]
    print_campaign_summary(rows, ["default", "alt"], lambda r: 0.5, width=8, verdict_lines=[])
    out = capsys.readouterr().out
    assert "holdout W/T/L = 1/0/0" in out
    assert "holdout cells without a score = 1" in out


def test_apply_op_reports_skipped_pairs(capsys):
    """12-F87: a pair whose operand is missing is named in a WARNING instead of leaving a silent index gap."""
    rb = importlib.import_module("fe_richops_bench")
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    out = rb._apply_op("product", X, [("a", "b"), ("a", "missing")], {("a", "b"): {}, ("a", "missing"): {}})
    assert list(out.columns) == ["product_0"]
    assert "1 of 2 pairs skipped" in capsys.readouterr().out


def test_abs_column_corr_matches_corrcoef_loop():
    """12-F92: the one-product correlation equals the per-column corrcoef loop, a constant column scoring 0."""
    rb = importlib.import_module("round4_residual_relay_bench")
    rng = np.random.default_rng(0)
    Xd = rng.normal(size=(200, 6))
    Xd[:, 3] = 1.0
    resid = Xd[:, 0] * 0.5 + rng.normal(size=200)
    expected = np.abs(np.nan_to_num([np.corrcoef(Xd[:, j], resid)[0, 1] for j in range(Xd.shape[1])]))
    np.testing.assert_allclose(rb.abs_column_corr(Xd, resid), expected, atol=1e-12)
    assert rb.abs_column_corr(Xd, resid)[3] == 0.0
