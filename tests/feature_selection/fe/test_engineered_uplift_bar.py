"""The uplift bar an engineered (one-dimensional) code has to clear over the larger operand is the joint's null bar scaled by the cell counts: the excess of the null uplift is the plug-in bias of the table, which grows with its cells."""

from __future__ import annotations

import pytest

from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_operand_floor import _beats_the_larger_operand, engineered_uplift_bar


@pytest.mark.parametrize(
    ("joint_bar", "k_eng", "k_joint", "expected"),
    [
        (5.281, 20, 484, 1.0 + 4.281 * 19 / 483),  # fixed20 at 10000 rows: a 484-cell joint, a 20-bin code
        (1.0, 20, 484, 1.0),  # no excess: nothing to scale
        (3.0, 600, 484, 3.0),  # a code as fine as the joint pays the joint's bar
        (3.0, 20, 1, 3.0),  # a degenerate table: unchanged
    ],
)
def test_the_bar_scales_with_the_cell_counts(joint_bar, k_eng, k_joint, expected):
    """``1 + (bar - 1) * (k_eng - 1) / (k_joint - 1)``, never above the joint's bar and never below one."""
    assert engineered_uplift_bar(joint_bar, k_eng, k_joint) == pytest.approx(expected)


def test_a_genuine_uplift_clears_the_scaled_bar_but_not_the_joint_bar():
    """F2 scaled profile, fixed20: engineered MI 0.125 over a larger operand of 0.097 (uplift 1.29) and a joint null bar of 5.28."""
    marginal = {0: 0.0292, 1: 0.097}.get
    assert not _beats_the_larger_operand(0.125, marginal, (0, 1), None, 0.5117, 5.281)
    assert _beats_the_larger_operand(0.125, marginal, (0, 1), None, 0.5117, 5.281, engineered_bar=engineered_uplift_bar(5.281, 20, 484))


def test_a_degraded_copy_of_one_operand_still_fails():
    """Engineered MI within 3 percent of the larger operand's own (the case the bar exists for) does not clear the scaled bar."""
    marginal = {0: 0.01, 1: 0.10}.get
    assert not _beats_the_larger_operand(0.1025, marginal, (0, 1), None, 0.11, 5.0, engineered_bar=engineered_uplift_bar(5.0, 20, 484))
