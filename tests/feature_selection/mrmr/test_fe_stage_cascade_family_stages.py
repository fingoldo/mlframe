"""Family stages of the FE cascade: target encoding, failure ledger, raw-floor frames and the encoded-feature gate."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._mrmr_fit_impl import _fe_stage_cascade_early_a as early_a
from mlframe.feature_selection.filters._mrmr_fit_impl import _fe_stage_cascade_early_b as early_b
from mlframe.feature_selection.filters._mrmr_fit_impl._friend_graph_and_redundancy import _group3


def test_binned_numeric_agg_scores_the_encoded_target(monkeypatch):
    """The family receives the same (joint-code) target as every other family, not the raw 2-D ``y``."""
    seen = {}

    def _fake_decide(func, X, y, **kwargs):
        """Capture the target handed to the family and return an empty result."""
        seen["y"] = y
        return X, [], []

    monkeypatch.setattr(early_b, "fe_decide_on_subsample", _fake_decide)
    X = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0)[::-1]})
    y_np = np.arange(10) % 3
    est = SimpleNamespace(hybrid_orth_features_=[], _fe_rejection_records_=[])
    early_b._stage_binned_numeric_agg(est, lambda *a, **k: True, X, y_np, {}, 0)
    assert seen["y"].shape == (10,)
    np.testing.assert_array_equal(seen["y"], y_np.astype(seen["y"].dtype))


def test_extra_basis_failure_lands_in_the_family_ledger(monkeypatch):
    """An exception in the extra-basis stage is recorded as a ``family_failed`` ledger row."""
    from mlframe.feature_selection.filters import _orthogonal_univariate_fe as ouf

    def _boom(*args, **kwargs):
        """Fail like a broken family."""
        raise RuntimeError("basis exploded")

    monkeypatch.setattr(ouf, "hybrid_orth_extra_basis_fe_with_recipes", _boom)
    est = SimpleNamespace(hybrid_orth_features_=[], _fe_rejection_records_=[], factors_names_to_use=None)
    X = pd.DataFrame({"a": np.arange(5.0)})
    out = early_a._stage_extra_orthogonal_bases(est, ("fourier",), X, np.arange(5), 3, {}, 0)
    assert out is X
    assert est._fe_rejection_records_
    assert any(getattr(r, "gate", None) == "family_failed" or (isinstance(r, dict) and r.get("gate") == "family_failed") for r in est._fe_rejection_records_)


def test_string_labels_keep_the_encoded_feature_protection(monkeypatch):
    """A string-labelled target is coded and handed to the held-out scorer instead of switching the protection off."""
    captured = {}

    def _fake_score(cf_tr, cf_va, cf_base, cf_y, *rest):
        """Capture the probe target."""
        captured["y"] = cf_y
        return rest[-3]

    monkeypatch.setattr(_group3, "_score_encoded_features_heldout", _fake_score)
    n = 60
    X = pd.DataFrame({"a": np.arange(n, dtype=float), "te": np.arange(n, dtype=float)[::-1]})
    est = SimpleNamespace(kfold_te_features_=["te"], random_seed=0)
    y = np.where(np.arange(n) % 2 == 0, "yes", "no")
    data = np.column_stack([np.arange(n), np.arange(n)[::-1]])
    _group3._encoded_feature_gate_pass(est, X, [0], y, data, ["a", "te"], {}, 0)
    assert captured["y"].shape == (n,)
    assert set(np.unique(captured["y"])) == {0.0, 1.0}
