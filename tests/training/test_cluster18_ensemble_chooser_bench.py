"""Regression test for audit 18-F20: the chooser bench ranks through the production chooser and the probe order is overridable."""

from types import SimpleNamespace


def _res(**oof):
    """A minimal ensemble result exposing OOF metrics."""
    return SimpleNamespace(metrics={"oof": dict(oof)})


def test_probe_order_override_changes_the_winner_through_the_production_function():
    """With ice first the low-ICE flavour wins, with roc_auc first the high-AUC one, both via ``_choose_ensemble_flavour_and_surface``."""
    from mlframe.models.ensembling._benchmarks.bench_ensemble_chooser_rank_metric import _AUC_FIRST, _ICE_FIRST, _choose

    fm = {"a": {"oof": {"ice": 0.01, "roc_auc": 0.70}}, "b": {"oof": {"ice": 0.05, "roc_auc": 0.90}}}
    assert _choose(fm, _ICE_FIRST) == "a"
    assert _choose(fm, _AUC_FIRST) == "b"


def test_default_probe_order_is_unchanged():
    """No override: the production default still decides (existing contract)."""
    from mlframe.training.core._ensemble_chooser import _choose_ensemble_flavour_and_surface

    assert _choose_ensemble_flavour_and_surface({"x": _res(roc_auc=0.6), "y": _res(roc_auc=0.8)}) == ("y", "oof")
