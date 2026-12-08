"""Target-name prefixes with no separator must not flag unrelated features."""

from __future__ import annotations

from mlframe.training.core._leakage_by_name import _common_prefix, target_named_features


def test_prefix_without_separator_is_empty():
    """``sales1`` / ``sales2`` share only a raw stem, which is not a naming prefix."""
    assert _common_prefix(["sales1", "sales2"]) == ""


def test_unrelated_feature_with_raw_stem_not_flagged():
    """A feature starting with the raw stem is left alone."""
    assert target_named_features(["salesperson_id"], ["sales1", "sales2"]) == []


def test_separator_prefix_still_flags():
    """A separator-terminated shared prefix keeps flagging."""
    assert target_named_features(["target_x"], ["target_a", "target_b"]) == ["target_x"]
