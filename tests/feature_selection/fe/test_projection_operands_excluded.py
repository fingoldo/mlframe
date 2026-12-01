"""Dense projections over many raw columns (random Fourier features, SIR directions) are not operands of the pair search on the full path: arithmetic on a projection of
every input builds the cross-signal compounds the selection must not admit. The fast search keeps them (it has no re-screen after the step)."""

from __future__ import annotations

from types import SimpleNamespace

from mlframe.feature_selection.filters._mrmr_fe_step._step_pool import _projection_operand_indices


def _est(fast: bool = False):
    """An estimator stub with one projection of each family."""
    return SimpleNamespace(random_fourier_features_=["rff__a_b_c_d_e__49"], sir_direction_features_=["sir__a_b_c_d_e__dir0"], fe_fast_search=fast)


COLS = ["a", "b", "rff__a_b_c_d_e__49", "(a__mul__b)", "sir__a_b_c_d_e__dir0"]


def test_projections_are_excluded_on_the_full_path():
    """The two projection columns are dropped from the operand pool; raw and pair columns stay."""
    assert _projection_operand_indices(_est(), COLS) == {2, 4}


def test_fast_search_and_the_switch_keep_them(monkeypatch):
    """The fast search and MLFRAME_FE_PROJECTION_OPERANDS=1 keep every column as an operand; an estimator without projections excludes nothing."""
    assert _projection_operand_indices(_est(fast=True), COLS) == set()
    monkeypatch.setenv("MLFRAME_FE_PROJECTION_OPERANDS", "1")
    assert _projection_operand_indices(_est(), COLS) == set()
    monkeypatch.delenv("MLFRAME_FE_PROJECTION_OPERANDS")
    assert _projection_operand_indices(SimpleNamespace(), COLS) == set()
