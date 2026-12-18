"""The device valid-cut words and tied runs of the bitset acceptance, made from tie flags the device presort leaves on the device, equal the host ones."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._honest_null_accept_bits import tied_runs, tied_runs_device, valid_cut_bits, valid_cut_bits_device


def _tie_matrix(k: int, n: int, density: float, seed: int) -> np.ndarray:
    """A random ``(k, n)`` uint8 tie-flag matrix whose last column is clear (a sorted column's last row never ties with the next)."""
    rng = np.random.default_rng(seed)
    t = (rng.random((k, n)) < density).astype(np.uint8)
    t[:, -1] = 0
    return t


@pytest.mark.parametrize("k,n,density,min_split", [(7, 1000, 0.3, 10), (3, 33, 0.5, 1), (5, 4097, 0.02, 100), (1, 64, 1.0, 5), (4, 31, 0.0, 2), (65, 300, 0.7, 3)])
def test_device_tie_passes_equal_host(k, n, density, min_split):
    """Both device passes give the host arrays bit for bit, including all-tied, tie-free and word-unaligned columns."""
    t = _tie_matrix(k, n, density, seed=k * n)
    t[0, : n // 2] = 1  # a long run that crosses many words
    d = cp.asarray(t)
    np.testing.assert_array_equal(cp.asnumpy(valid_cut_bits_device(cp, d, n, min_split)), valid_cut_bits(t, n, min_split))
    for got, want in zip(tied_runs_device(cp, d), tied_runs(t)):
        assert got.dtype == cp.int32
        np.testing.assert_array_equal(cp.asnumpy(got), want)
