"""12-F44 / 12-F47 / 12-F48 / 12-F49: banner-free headline block, None- and zero-safe summary means, importable shootout module."""

import math

from mlframe.feature_selection._benchmarks.fs_hybrid._report_blocks import headline_block


def test_headline_block_without_banner_has_no_title_lines():
    """No verdicts: the banner form has the title, the bannerless form is empty."""
    assert any("HEADLINE" in line for line in headline_block([]))
    assert headline_block([], with_banner=False) == []


def test_mean_of_keeps_zero_and_drops_missing():
    """An exact 0.0 counts, None and NaN do not, and all-missing gives NaN."""
    from mlframe.feature_selection._benchmarks.fs_hybrid import importance_shootout as sh

    assert sh._mean_of([0.0, 1.0, None, float("nan")], 3) == 0.5
    assert math.isnan(sh._mean_of([None, None], 3))
    assert math.isnan(sh._mean_of([], 3))


def test_static_expected_to_break_table_matches_the_builders():
    """12-F43: the static table equals what each cheap bed declares, and the index reads it without building a bed."""
    from mlframe.feature_selection._benchmarks.fs_hybrid import adversarial_scenarios as adv

    assert set(adv.EXPECTED_TO_BREAK) == set(adv.ADVERSARIAL_SCENARIOS)
    for name in ("null_p10", "group_additive", "xor3", "linear_gaussian_lowdim_n200"):
        assert tuple(adv.ADVERSARIAL_SCENARIOS[name](0)[2]["expected_to_break"]) == adv.EXPECTED_TO_BREAK[name]
    assert "xor3" in adv.expected_to_break_index(["xor3"])["mrmr"]
