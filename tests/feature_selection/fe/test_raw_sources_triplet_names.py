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
