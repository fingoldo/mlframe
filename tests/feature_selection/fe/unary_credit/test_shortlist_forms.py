"""The cheap form screen of the interaction credit keeps the forms that lead on a row subsample, and leaves small inputs alone."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters._unary_credit_interaction import SCREEN_ROWS, SHORTLIST_FORMS, partner_basis, shortlist_forms
from mlframe.feature_selection.filters._unary_credit_stats import candidate_forms


def _inputs(n: int, seed: int = 0):
    """A column whose log carries a product with the partner, the partner, a target and the forms."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 3.0, n)
    z = rng.uniform(0.5, 3.0, n)
    y = np.log(x) * z + 0.3 * rng.standard_normal(n)
    return x, y, [z], [partner_basis(z, z)], candidate_forms(x)


def test_small_input_keeps_every_form(monkeypatch):
    """Under twice the screen rows the screen is skipped."""
    monkeypatch.delenv("MLFRAME_CREDIT_SHORTLIST", raising=False)
    x, y, mains, bases, forms = _inputs(2 * SCREEN_ROWS - 1)
    assert shortlist_forms(x, y, mains, bases, forms) is forms


def test_switch_zero_keeps_every_form(monkeypatch):
    """``MLFRAME_CREDIT_SHORTLIST=0`` turns the screen off."""
    monkeypatch.setenv("MLFRAME_CREDIT_SHORTLIST", "0")
    x, y, mains, bases, forms = _inputs(10_000)
    assert shortlist_forms(x, y, mains, bases, forms) is forms


def test_screen_keeps_the_count_in_order_and_the_log_form(monkeypatch):
    """The default keeps ``SHORTLIST_FORMS`` forms in their original order, and the true ``log`` form is among them."""
    monkeypatch.delenv("MLFRAME_CREDIT_SHORTLIST", raising=False)
    x, y, mains, bases, forms = _inputs(10_000)
    kept = shortlist_forms(x, y, mains, bases, forms)
    assert len(kept) == SHORTLIST_FORMS < len(forms)
    positions = [forms.index(f) for f in kept]
    assert positions == sorted(positions)
    assert "log" in {f.name for f in kept}
