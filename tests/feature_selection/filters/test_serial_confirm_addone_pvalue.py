"""AUD23-14: the serial Fleuret confirm reports the add-one p-value once the budget can resolve it, and keeps the raw rate at the tiny budgets that it would starve."""

from types import SimpleNamespace

import numpy as np
import pytest

from mlframe.feature_selection.filters import _confirm_predictor_helpers as H


def _ctx(budget: int):
    """A context of one worker (the serial branch) with the given permutation budget."""
    return SimpleNamespace(
        full_npermutations=budget, selected_vars=[0], factors_nbins=np.array([4, 4, 4]), factors_names=["a", "b", "y"], max_confirmation_cand_nbins=10**9,
        max_failed=10**6, random_seed=1, verbose=0, ndigits=3, fe_confirm_undersample_rows_per_cell=0.0, n_workers=1,
    )


@pytest.mark.parametrize("budget, expected", [(99, 1.0 - 1.0 / 100.0), (19, 1.0 - 1.0 / 20.0), (3, 1.0)])
def test_clean_null_confidence_follows_the_budget(monkeypatch, budget, expected):
    """No exceedance in the whole budget: confidence 1 - 1/(B + 1) from the add-one budget, and exactly 1.0 only below the resolvable budget."""
    monkeypatch.setattr(H, "_recheck_counts", lambda *a, **k: (0, budget))
    monkeypatch.setattr(H, "take_precomputed_recheck", lambda *a, **k: None)
    _gain, confidence = H.fleuret_conditional_recheck(_ctx(budget), (1,), 0.5, 0.5, 1.0)
    assert confidence == pytest.approx(expected)


def test_failures_lower_the_add_one_confidence(monkeypatch):
    """5 exceedances in 99 draws: p = 6/100."""
    monkeypatch.setattr(H, "_recheck_counts", lambda *a, **k: (5, 99))
    monkeypatch.setattr(H, "take_precomputed_recheck", lambda *a, **k: None)
    _gain, confidence = H.fleuret_conditional_recheck(_ctx(99), (1,), 0.5, 0.5, 1.0)
    assert confidence == pytest.approx(1.0 - 6.0 / 100.0)
