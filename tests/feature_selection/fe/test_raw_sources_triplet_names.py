"""The raw sources of a triplet / cross-basis column name: ``*`` joins the operands, so the compound counts as multi-source."""

from __future__ import annotations

from mlframe.feature_selection.filters._mrmr_fit_impl._residual_rescue_stage import _raw_sources


def test_triplet_name_has_its_three_operands_as_sources():
    """``x1*x2*x3__T1_T1_T1`` is built from three raw columns."""
    raw = frozenset({"x1", "x2", "x3", "noise_0"})
    assert _raw_sources("x1*x2*x3__T1_T1_T1", raw) == frozenset({"x1", "x2", "x3"})


def test_pair_and_function_names_keep_their_sources():
    """The function-call, suffix and plain-column spellings still resolve."""
    raw = frozenset({"a", "b", "c"})
    assert _raw_sources("div(sqr(a),abs(b))", raw) == frozenset({"a", "b"})
    assert _raw_sources("a__haar_j1k0", raw) == frozenset({"a"})
    assert _raw_sources("c", raw) == frozenset({"c"})


def test_random_fourier_block_name_has_its_block_columns_as_sources():
    """``rff__rel_0_rel_1__3`` joins the block's columns with ``_``, which the column names hold too; before the fix it resolved to no source at all."""
    raw = frozenset({"rel_0", "rel_1", "rel_2", "x"})
    assert _raw_sources("rff__rel_0_rel_1__3", raw) == frozenset({"rel_0", "rel_1"})
    assert _raw_sources("rff__x_rel_2__0", raw) == frozenset({"x", "rel_2"})
    assert _raw_sources("rff__unknown_col__1", raw) == frozenset()
