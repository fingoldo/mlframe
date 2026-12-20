"""The raw operands of an engineered column name: a pair column ``a__add__b`` is built from both ``a`` and ``b``, not only from the part before the first ``__``."""

from mlframe.feature_selection.filters._mrmr_fit_impl._finalise import raw_operands_of_token, surviving_recipe_operands

RAWS = {"a", "b", "e", "x_1", "long__name"}


def test_a_raw_token_is_its_own_operand():
    """A token that is a raw name is returned as is."""
    assert raw_operands_of_token("a", RAWS) == ["a"]


def test_a_pair_token_has_both_operands():
    """``a__add__e`` holds ``a`` and ``e``; before the fix only ``a`` was found, so ``e`` stayed in the rescue pool beside the composite built from it."""
    assert raw_operands_of_token("a__add__e", RAWS) == ["a", "e"]


def test_a_suffixed_leg_keeps_its_raw():
    """A one-operand leg such as ``a__relu_gt`` names ``a``; the suffix is not a raw."""
    assert raw_operands_of_token("a__relu_gt", RAWS) == ["a"]


def test_a_raw_name_holding_the_separator_is_matched_whole():
    """``long__name`` is one raw column, matched as the longest run, and not split into two unknown parts."""
    assert raw_operands_of_token("long__name__mul__b", RAWS) == ["long__name", "b"]


def test_a_repeated_operand_is_listed_once():
    """``a__mul__a`` is a square of ``a``: one operand."""
    assert raw_operands_of_token("a__mul__a", RAWS) == ["a"]


def test_no_raw_part_gives_nothing():
    """An empty token or one with no raw part names no operand."""
    assert raw_operands_of_token("", RAWS) == []
    assert raw_operands_of_token("sqr", RAWS) == []
    assert raw_operands_of_token("foo__bar", RAWS) == []


def test_surviving_recipe_operands_reads_every_operand_of_nested_names():
    """The composite ``add(sqr(a),cbrt((a__add__e)))`` and the pair ``(b__mul__x_1)`` together hold ``a``, ``e``, ``b`` and ``x_1``."""
    recipes = ["add(sqr(a),cbrt((a__add__e)))", "(b__mul__x_1)"]
    assert surviving_recipe_operands(recipes, RAWS) == {"a", "e", "b", "x_1"}
