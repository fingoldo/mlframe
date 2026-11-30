"""Cluster 21 regression for 21-F25: the matplotlib heatmap panels share one cell-text helper (audit 2026-11-20)."""


def test_heatmap_and_confusion_margins_share_one_cell_text_helper():
    """21-F25: both panels draw their cell text through _draw_cell_text, not two copies of the loop."""
    import numpy as np

    from mlframe.reporting import colors
    from mlframe.reporting.charts.multiclass import compose_multiclass_figure
    from mlframe.reporting.renderers import _matplotlib_heatmap as hm
    from mlframe.reporting.renderers.base import get_renderer
    from mlframe.reporting.spec import FigureSpec, HeatmapPanelSpec

    calls: list[tuple] = []
    real_batch = colors.auto_text_colors_batch

    def counting_batch(values, *args, **kwargs):
        """Record each colormap sample the cell-text helper takes, then sample for real."""
        calls.append(np.shape(values))
        return real_batch(values, *args, **kwargs)

    drawn: list[int] = []
    real_draw = hm._draw_cell_text

    def spy_draw(ax, p, cmap_name, vmin, vmax):
        """Record that a panel went through the shared helper."""
        drawn.append(1)
        return real_draw(ax, p, cmap_name, vmin, vmax)

    rng = np.random.default_rng(0)
    heat = HeatmapPanelSpec(
        matrix=rng.random((3, 3)),
        row_labels=("a", "b", "c"),
        col_labels=("x", "y", "z"),
        cell_text=rng.random((3, 3)),
    )
    y = rng.integers(0, 3, size=300)
    proba = rng.dirichlet([1.0] * 3, size=300)
    margins_fig = compose_multiclass_figure(y, proba, [0, 1, 2], panels_template="CONFUSION_MARGINS")
    renderer = get_renderer("matplotlib")
    colors.auto_text_colors_batch = counting_batch
    hm._draw_cell_text = spy_draw
    try:
        renderer.render(FigureSpec(panels=((heat,),), figsize=(4.0, 4.0)))
        assert (len(drawn), len(calls)) == (1, 1)
        renderer.render(margins_fig)
        assert (len(drawn), len(calls)) == (2, 2)
    finally:
        colors.auto_text_colors_batch = real_batch
        hm._draw_cell_text = real_draw
