"""Regression: ``render_prediction_stability_diagnostic`` must not crash when ``member_test_preds`` and
``test_target`` have different row counts -- and must not draw a chart from rows that are not the same rows.

They come from different upstream slices (e.g. an ensemble-scoring pass over more rows than the target was
subsampled to). The old alignment truncated to the shorter length, so a y_true SHORTER than member_preds left them mismatched and
``compose_prediction_stability_figure``'s ``abs_error = yt - res.ensemble_mean`` raised a raw
``ValueError: operands could not be broadcast together with shapes (500,) (1500,)``. Truncating both sides instead (audit 26-F24) would
pair every error with ANOTHER row's target and still draw, so the dispatcher now refuses with a warning and returns False in both directions.
Surfaced by src/mlframe/_benchmarks/profiling/bug_hunt_fuzz_chains.py.
"""

from __future__ import annotations

import logging

import numpy as np

from mlframe.reporting.diagnostics_dispatch import render_prediction_stability_diagnostic


def test_shorter_y_true_than_member_preds_does_not_raise(tmp_path, caplog):
    """A y_true shorter than member_preds is refused with a warning (False), not drawn from misaligned rows and not raised."""
    rng = np.random.default_rng(0)
    n_mp, n_yt = 1500, 500
    member_preds = rng.random((n_mp, 3))
    y_true = rng.random(n_yt)

    with caplog.at_level(logging.WARNING, logger="mlframe.reporting._diagnostics_dispatch_extra"):
        ok = render_prediction_stability_diagnostic(
            member_preds=member_preds,
            y_true=y_true,
            plot_outputs="plotly[html]",
            base_path=str(tmp_path / "chart"),
            metrics_dict={},
        )
    assert ok is False
    assert any("not the same rows" in r.getMessage() for r in caplog.records)
    assert not list(tmp_path.iterdir()), "a chart was written from rows that do not line up"


def test_longer_y_true_than_member_preds_does_not_raise(tmp_path, caplog):
    """A y_true longer than member_preds is refused the same way: the rows are not the same rows."""
    rng = np.random.default_rng(1)
    n_mp, n_yt = 500, 1500
    member_preds = rng.random((n_mp, 3))
    y_true = rng.random(n_yt)

    with caplog.at_level(logging.WARNING, logger="mlframe.reporting._diagnostics_dispatch_extra"):
        ok = render_prediction_stability_diagnostic(
            member_preds=member_preds,
            y_true=y_true,
            plot_outputs="plotly[html]",
            base_path=str(tmp_path / "chart"),
            metrics_dict={},
        )
    assert ok is False
    assert any("not the same rows" in r.getMessage() for r in caplog.records)
    assert not list(tmp_path.iterdir()), "a chart was written from rows that do not line up"


def test_equal_row_counts_still_draw(tmp_path):
    """The refusal is only for mismatched rows: a target with the members' row count renders."""
    rng = np.random.default_rng(2)
    ok = render_prediction_stability_diagnostic(
        member_preds=rng.random((500, 3)),
        y_true=rng.random(500),
        plot_outputs="plotly[html]",
        base_path=str(tmp_path / "chart"),
        metrics_dict={},
    )
    assert ok is True
