"""Cluster 21 regression for 21-F25: the matplotlib heatmap panels share one cell-text helper (audit 2026-11-20)."""


def test_heatmap_and_confusion_margins_share_one_cell_text_helper():
    """21-F25: both panels draw their cell text through _draw_cell_text, not two copies of the loop."""
    import inspect

    from mlframe.reporting.renderers import _matplotlib_heatmap as hm

    assert hasattr(hm, "_draw_cell_text")
    assert inspect.getsource(hm).count("auto_text_colors_batch(") == 1
