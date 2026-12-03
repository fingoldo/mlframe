"""The speculative credit run: the overlay isolates what it writes, adoption copies it onto the estimator, a discarded run leaves the estimator alone, and the switch turns it off."""

from types import SimpleNamespace

import pytest

from mlframe.feature_selection.filters._mrmr_fit_impl import _credit_speculation as spec


def test_overlay_reads_through_and_keeps_writes_apart():
    """Reads fall through to the estimator (an absent attribute raises so getattr defaults work); writes stay in the layer."""
    base = SimpleNamespace(a=1, shared=[1, 2])
    layer = spec._Overlay(base)
    assert layer.a == 1 and getattr(layer, "missing", "dflt") == "dflt"
    layer.a = 2
    layer.b = 3
    assert layer.a == 2 and base.a == 1 and not hasattr(base, "b")
    assert layer.written == {"a": 2, "b": 3}


def _fake_credit(monkeypatch, result):
    """``credit_unary_forms`` replaced by a function that writes two attributes and returns ``result``."""
    import mlframe.feature_selection.filters._fe_unary_credit as credit

    def fake(mrmr, X, y, names, *, seed=0, verbose=0):
        """Records the call on the (overlay) estimator."""
        mrmr.unary_forms_ = {"x": "log"}
        mrmr._unary_credit_done_key_ = ("k", seed)
        return result

    monkeypatch.setattr(credit, "credit_unary_forms", fake)


def test_adopt_copies_the_written_attributes_and_returns_the_result(monkeypatch):
    """After ``adopt`` the estimator holds what the run wrote, and the caller gets the run's result."""
    _fake_credit(monkeypatch, [("recipe", "log(x)")])
    est = SimpleNamespace(unary_forms_={}, _unary_credit_done_key_=None)
    run = spec.SpeculativeCredit(est, None, None, ["x"], 7, 0)
    assert est.unary_forms_ == {}  # nothing leaks before adoption
    assert run.adopt(est) == [("recipe", "log(x)")]
    assert est.unary_forms_ == {"x": "log"} and est._unary_credit_done_key_ == ("k", 7)


def test_discard_leaves_the_estimator_untouched(monkeypatch):
    """A discarded run waits for its end and changes nothing on the estimator."""
    _fake_credit(monkeypatch, [])
    est = SimpleNamespace(unary_forms_={}, _unary_credit_done_key_=None)
    spec.SpeculativeCredit(est, None, None, ["x"], 1, 0).discard()
    assert est.unary_forms_ == {} and est._unary_credit_done_key_ is None


def test_a_failed_run_raises_on_adopt_and_is_silent_on_discard(monkeypatch):
    """The caller of ``adopt`` falls back to the serial credit on an exception; ``discard`` never raises."""
    import mlframe.feature_selection.filters._fe_unary_credit as credit

    def boom(*a, **k):
        """Always fails."""
        raise RuntimeError("no")

    monkeypatch.setattr(credit, "credit_unary_forms", boom)
    est = SimpleNamespace()
    with pytest.raises(RuntimeError):
        spec.SpeculativeCredit(est, None, None, [], 0, 0).adopt(est)
    spec.SpeculativeCredit(est, None, None, [], 0, 0).discard()


def test_switch(monkeypatch):
    """``MLFRAME_CREDIT_SPECULATE=0`` turns the overlap off; it is on by default."""
    monkeypatch.delenv("MLFRAME_CREDIT_SPECULATE", raising=False)
    assert spec.speculation_enabled()
    monkeypatch.setenv("MLFRAME_CREDIT_SPECULATE", "0")
    assert not spec.speculation_enabled()
