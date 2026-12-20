"""``valid_cut_bits`` (one parallel pass) gives the words of the padded-bytes + ``packbits`` form for every row count, split floor and flag dtype."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._honest_null_accept_bits import valid_cut_bits


def _reference(tie: np.ndarray, n: int, min_split: int) -> np.ndarray:
    """The numpy form the kernel replaced."""
    k = int(tie.shape[0])
    words = (n + 31) // 32
    pos = np.arange(n)
    in_range = (pos <= n - 2) & (pos + 1 >= min_split) & (n - pos - 1 >= min_split)
    mask = (np.asarray(tie) == 0) & in_range[None, :]
    padded = np.zeros((k, words * 32), dtype=np.uint8)
    padded[:, :n] = mask
    return np.ascontiguousarray(np.packbits(padded, axis=1, bitorder="little").view(np.uint32))


@pytest.mark.parametrize("n", [1, 2, 3, 31, 32, 33, 63, 64, 65, 1000, 100_003])
@pytest.mark.parametrize("min_split", [0, 1, 2, 5, 40])
@pytest.mark.parametrize("dtype", [np.uint8, np.bool_])
def test_matches_the_packbits_form(n, min_split, dtype):
    """Words at both ends (partly inside the valid range) and inside it, tie rates from none to most, flags as bytes or booleans."""
    rng = np.random.default_rng(n * 31 + min_split)
    tie = np.concatenate([np.zeros((1, n)), rng.random((3, n)) < 0.05, rng.random((2, n)) < 0.9]).astype(dtype)
    got = valid_cut_bits(tie, n, min_split)
    want = _reference(tie, n, min_split)
    assert got.dtype == np.uint32 and got.shape == want.shape
    assert np.array_equal(got, want)


def test_a_column_slice_is_read_as_its_values():
    """A non-contiguous slice of the flags gives the words of its contiguous copy."""
    rng = np.random.default_rng(0)
    tie = (rng.random((6, 500)) < 0.1).astype(np.uint8)
    view = tie[::2]
    assert np.array_equal(valid_cut_bits(view, 500, 3), _reference(np.ascontiguousarray(view), 500, 3))
