"""Regression tests for small reporting defects: skip notices on disk, empty slice columns, delta-table alignment, blank NaN heatmap cells, tie-block means."""

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def test_per_instance_skip_writes_notice_and_closes_figure(tmp_path):
    """A skipped per-instance SHAP call writes its reason to ``plot_file`` and leaves no open figure."""
    from mlframe.reporting.charts import shap_per_instance as spi

    before = set(plt.get_fignums())
    res = spi._skip("because", str(tmp_path / "skip"), "matplotlib[png]")
    assert res.skipped == "because"
    assert res.paths
    assert (tmp_path / "skip.png").exists()
    assert set(plt.get_fignums()) == before


def test_empty_slice_result_has_ci_columns():
    """The no-slice result carries the same error_ratio_lo/hi columns as the populated table."""
    from mlframe.reporting.charts.slice_finder import _empty_slice_result

    res = _empty_slice_result("(no data)", "t", float("nan"), [])
    assert "error_ratio_lo" in res.table.columns
    assert "error_ratio_hi" in res.table.columns


def test_delta_table_header_and_cells_share_width():
    """Each header cell and each data cell of the delta table is 8 characters wide."""
    from mlframe.reporting.charts.split_comparison import OverfitVerdict, _delta_table_panel

    per = {k: {"ROC_AUC": v, "PR_AUC": v, "KS": v, "ECE": v, "Brier": v} for k, v in (("train", 0.9), ("val", 0.8), ("test", 0.7))}
    verdict = OverfitVerdict("green", "OK", "reason", 0.0, "ROC_AUC")
    panel = _delta_table_panel("binary", ["train", "val", "test"], per, verdict)
    lines = panel.text.split(chr(10))
    header = next(ln for ln in lines if ln.startswith("metric"))

    assert header[9:].split() == ["tr->va", "va->te", "tr->te"]
    assert header.index("va->te") - header.index("tr->va") == 8
    assert header.index("tr->te") - header.index("va->te") == 8


def test_matplotlib_heatmap_nan_cell_text_is_blank():
    """A NaN cell in a heatmap with cell_text draws no ``nan`` literal."""
    from mlframe.reporting.renderers._matplotlib_heatmap import _draw_cell_text

    class _P:
        """Minimal stand-in for a heatmap panel spec."""

        matrix = np.array([[1.0, np.nan], [0.5, 0.2]])
        cell_text = matrix
        text_format = ".2f"

    fig, ax = plt.subplots()
    try:
        _draw_cell_text(ax, _P(), "viridis", 0.0, 1.0)
        texts = [t.get_text() for t in ax.texts]
    finally:
        plt.close(fig)
    assert texts == ["1.00", "0.50", "0.20"]


def test_risk_coverage_tie_blocks_take_block_mean():
    """Tied confidences share the mean loss of their block, independent of input row order."""
    from mlframe.reporting.charts.risk_coverage import compute_risk_coverage

    conf = np.array([0.9, 0.9, 0.5, 0.5, 0.5, 0.1])
    y_true = np.array([0.0, 2.0, 1.0, 1.0, 4.0, 0.0])
    y_pred = np.zeros(6)
    cov, _acc, risk, _aurc, full_risk, signal = compute_risk_coverage(y_true, y_pred, task="regression", confidence=conf)
    assert signal
    # block means: [1, 1] then [2, 2, 2] then [0]; running mean of the block-mean loss
    assert risk == pytest.approx(np.cumsum([1, 1, 2, 2, 2, 0]) / np.arange(1, 7))
    assert full_risk == pytest.approx(8 / 6)
    assert cov[-1] == 1.0
