"""The labels of a bar chart are thinned after the layout."""

from __future__ import annotations


def test_the_deferred_bar_budget_still_runs_after_the_layout():
    """``PlotlyRenderer._bar`` is exempt only because a later pass thins its labels; pin that pass.

    Without this the exemption above would be a hole: dropping the ``_bar_tick_budget`` call from
    ``render()`` would leave every bar label drawn and the gate silent about it.
    """
    import numpy as np

    from mlframe.reporting.renderers.plotly import PlotlyRenderer
    from mlframe.reporting.spec import BarPanelSpec, FigureSpec

    cats = tuple(f"category_number_{i}" for i in range(80))
    panel = BarPanelSpec(categories=cats, values=np.linspace(0.0, 1.0, len(cats)), title="t", orientation="horizontal")
    fig = PlotlyRenderer().render(FigureSpec(panels=((panel,),), figsize=(6.0, 4.0)))
    drawn = list(fig.layout.yaxis.ticktext or ())
    assert 0 < len(drawn) < len(cats), f"{len(drawn)} of {len(cats)} bar labels survived; the deferred budget did not run"
