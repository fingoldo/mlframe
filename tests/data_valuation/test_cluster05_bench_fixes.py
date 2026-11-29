"""Regression test for audit 05-F4: the training-weight adapter profile reports its growth ratio."""

from mlframe.data_valuation._benchmarks.profile_training_weight_adapter import growth_report


def test_growth_report_compares_wall_growth_with_n_train_growth():
    """The report names both ratios so a regressed cap is visible."""
    line = growth_report({20_000: 1.0, 2_000_000: 3.0})
    assert "n_train x100" in line and "wall x3.0" in line
