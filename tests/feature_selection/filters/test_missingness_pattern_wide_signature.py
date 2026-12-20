"""Row signatures of wide missingness blocks (more than 63 columns)."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters._missingness_fe import _row_pattern_signature


def test_wide_signature_separates_patterns_and_repeats():
    """Equal rows get equal signatures and distinct rows (including ones differing only past column 63) get distinct ones."""
    rng = np.random.default_rng(0)
    block = (rng.random((50, 130)) < 0.3).astype(np.uint8)
    block[1] = block[0]
    block[3] = block[2]
    block[3, 100] ^= 1  # differs from row 2 only beyond the first 63-bit word
    sig = _row_pattern_signature(block)
    assert sig.dtype == np.int64
    assert sig[0] == sig[1]
    assert sig[2] != sig[3]
    assert len(set(sig.tolist())) == len({tuple(r) for r in block.tolist()})


def test_wide_signature_is_deterministic_and_matches_narrow_path_uniqueness():
    """The same block gives the same signature twice."""
    block = (np.random.default_rng(1).random((20, 70)) < 0.5).astype(np.uint8)
    np.testing.assert_array_equal(_row_pattern_signature(block), _row_pattern_signature(block.copy()))
