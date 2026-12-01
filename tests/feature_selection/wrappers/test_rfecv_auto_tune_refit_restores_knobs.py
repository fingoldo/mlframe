"""A refit must re-derive auto-tuned knobs from the new data, not stack on the previous fit's tuned values."""

from types import SimpleNamespace


from mlframe.feature_selection.wrappers import _auto_tune
from mlframe.feature_selection.wrappers.rfecv._configs import SearchConfig
from mlframe.feature_selection.wrappers.rfecv._fit import _apply_auto_tune


def _stub_suggestion(monkeypatch, values):
    """Make the auto-tuner suggest ``values`` for max_noimproving_iters, one per call."""
    calls = iter(values)

    def fake_suggest(_fp):
        """Return a SearchConfig whose only explicitly-set field is the next suggested value."""
        return SearchConfig(max_noimproving_iters=next(calls)), SimpleNamespace(model_fields_set=set()), SimpleNamespace(model_fields_set=set())

    monkeypatch.setattr(_auto_tune.DataFingerprint, "from_xy", staticmethod(lambda X, y: "fp"))
    monkeypatch.setattr(_auto_tune, "suggest_configs", fake_suggest)
    monkeypatch.setattr(_auto_tune, "explain_suggestion", lambda fp: "expl")


def test_refit_rederives_tuned_knob_from_new_data(monkeypatch):
    """Second fit sees the constructor default again, so it is tuned afresh instead of being treated as a user override."""
    _stub_suggestion(monkeypatch, [7, 11])
    est = SimpleNamespace(auto_tune=True, verbose=0, max_noimproving_iters=SearchConfig().max_noimproving_iters)
    _apply_auto_tune(est, None, None)
    assert est.max_noimproving_iters == 7
    _apply_auto_tune(est, None, None)
    assert est.max_noimproving_iters == 11


def test_refit_keeps_value_the_caller_changed_after_fit(monkeypatch):
    """A knob the caller set between fits is a user override and must survive the restore step."""
    _stub_suggestion(monkeypatch, [7, 11])
    default = SearchConfig().max_noimproving_iters
    est = SimpleNamespace(auto_tune=True, verbose=0, max_noimproving_iters=default)
    _apply_auto_tune(est, None, None)
    est.max_noimproving_iters = 99
    _apply_auto_tune(est, None, None)
    assert est.max_noimproving_iters == 99
    assert est.auto_tune_decision_["applied"] == {}


def test_auto_tune_off_restores_previous_tuned_knob(monkeypatch):
    """Turning auto_tune off before a refit puts the constructor value back."""
    _stub_suggestion(monkeypatch, [7])
    default = SearchConfig().max_noimproving_iters
    est = SimpleNamespace(auto_tune=True, verbose=0, max_noimproving_iters=default)
    _apply_auto_tune(est, None, None)
    assert est.max_noimproving_iters == 7
    est.auto_tune = False
    _apply_auto_tune(est, None, None)
    assert est.max_noimproving_iters == default
    assert est._auto_tune_applied_ is False
