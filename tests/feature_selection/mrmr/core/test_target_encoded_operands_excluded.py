"""Out-of-fold target-encoded columns are not operands of the pair search.

A composite built on such a column is admitted on its out-of-fold fit values but serves the full-data replay; on ratio_plus_trig / lognormal / s305 the composite
``add(invqubed(add(reciproc((a__add__c)),invcbrt(opat__a_c_k))),prewarp(...))`` cut the tree score of the selected set to 0.682 against 0.755 raw-only (0.774 with
the exclusion)."""

from types import SimpleNamespace

from mlframe.feature_selection.filters._mrmr_fe_step._step_pool import _target_encoded_operand_indices


def test_ordinal_pattern_and_kfold_te_columns_are_excluded(monkeypatch):
    """Columns of the two out-of-fold rosters are excluded; every other column stays an operand."""
    monkeypatch.delenv("MLFRAME_FE_TE_OPERANDS", raising=False)
    est = SimpleNamespace(ordinal_pattern_features_=["opat__a_c_k"], kfold_te_features_=["city__kte"])
    cols = ["a", "opat__a_c_k", "(a__add__c)", "city__kte", "sin(d)"]
    assert _target_encoded_operand_indices(est, cols) == {1, 3}


def test_env_switch_keeps_them(monkeypatch):
    """``MLFRAME_FE_TE_OPERANDS=1`` keeps the old behaviour; an estimator without the rosters excludes nothing."""
    est = SimpleNamespace(ordinal_pattern_features_=["opat__a_c_k"])
    monkeypatch.setenv("MLFRAME_FE_TE_OPERANDS", "1")
    assert _target_encoded_operand_indices(est, ["opat__a_c_k"]) == set()
    monkeypatch.delenv("MLFRAME_FE_TE_OPERANDS")
    assert _target_encoded_operand_indices(SimpleNamespace(), ["opat__a_c_k"]) == set()
