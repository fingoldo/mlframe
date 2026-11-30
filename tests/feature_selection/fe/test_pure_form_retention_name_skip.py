"""The pure-form retention skips a candidate whose name is an existing column name, a second form for a pair that already survives, and stops at the cap (AUD23-41: the name-only skip is the by-design convention)."""

from __future__ import annotations

from types import SimpleNamespace

from mlframe.feature_selection.filters._fe_pure_form_retention import _retain_usable_pure_cand_usable


def _cand(name, src, recipe=True):
    """A candidate with a name, the two source columns and (or not) a recipe."""
    return SimpleNamespace(name=name, src=src, recipe=SimpleNamespace(name=name) if recipe else None)


def _run(cands, existing=(), max_added=10):
    """The retained ``(recipe, name)`` pairs and the covered pairs after one pass."""
    out: list = []
    covered: set = set()
    names = set(existing)
    _retain_usable_pure_cand_usable(cands, covered, names, out, max_added)
    return out, covered, names


def test_a_name_that_exists_is_skipped_whatever_the_recipe():
    """A candidate named like an existing engineered column is dropped (a second recipe under one name would overwrite the column), a new name is kept."""
    out, covered, names = _run([_cand("mul(a,b)", ("a", "b")), _cand("div(a,c)", ("a", "c"))], existing={"mul(a,b)"})
    assert [n for _, n in out] == ["div(a,c)"]
    assert covered == {frozenset(("a", "c"))}
    assert names == {"mul(a,b)", "div(a,c)"}


def test_second_form_of_a_covered_pair_is_skipped():
    """Only one pure form per pair survives: the first with a new name wins."""
    out, _, _ = _run([_cand("mul(a,b)", ("a", "b")), _cand("div(a,b)", ("a", "b"))])
    assert [n for _, n in out] == ["mul(a,b)"]


def test_raw_passthrough_and_non_pair_candidates_are_ignored():
    """No recipe (raw passthrough) and a source set that is not exactly two columns are not retained."""
    out, _, _ = _run([_cand("a", ("a",), recipe=False), _cand("f(a)", ("a",)), _cand("g(a,b,c)", ("a", "b", "c"))])
    assert out == []


def test_cap_stops_the_pass():
    """With ``max_added=1`` the second eligible pair is not retained."""
    out, _, _ = _run([_cand("mul(a,b)", ("a", "b")), _cand("mul(c,d)", ("c", "d"))], max_added=1)
    assert [n for _, n in out] == ["mul(a,b)"]
