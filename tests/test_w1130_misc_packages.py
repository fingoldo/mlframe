"""Regression tests for the 2026-11-30 audit findings 33-F1, 34-F1, 35-F1, 36-F1, 37-F1."""

import inspect

import numpy as np
import pandas as pd


def test_w1130_36_f1_update_data_false_keeps_caller_dtypes() -> None:
    """analyse_and_clean_features(update_data=False) must not turn the caller's object column into category."""
    from mlframe.preprocessing.cleaning import analyse_and_clean_features

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"c": rng.choice(list("abc"), 3000), "x": rng.normal(size=3000)})
    analyse_and_clean_features(df, verbose=False)
    assert df["c"].dtype == object or str(df["c"].dtype) in ("str", "string")


def test_w1130_34_f1_mae_seq_is_jitted() -> None:
    """The sequential MAE kernel exposes py_func like its siblings."""
    from mlframe.metrics.regression import _regression_metrics as m

    assert hasattr(m._fast_mae_seq, "py_func")


def test_w1130_33_f1_explainer_uses_link_kwarg() -> None:
    """The fallback shap.Explainer call passes link=, not links=."""
    from mlframe.inference import explainability

    src = inspect.getsource(explainability)
    assert "links=shap.links" not in src


def test_w1130_37_f1_join_keeps_pending_hooks() -> None:
    """join() source only runs hooks whose future is done."""
    from mlframe.reporting import _async_render

    assert "fh[0].done()" in inspect.getsource(_async_render)


def test_w1130_35_f1_diversity_realigns_gate_preds() -> None:
    """The diversity filter realigns gate_preds after dropping members."""
    from mlframe.models.ensembling import score

    src = inspect.getsource(score._apply_diversity_and_flavour_filters)
    assert "realign_gate_preds(_pre_div_members" in src
