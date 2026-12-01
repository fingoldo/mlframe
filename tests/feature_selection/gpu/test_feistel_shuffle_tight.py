"""The tight Feistel shuffle (unbalanced network on the smallest power of two holding n) gives a permutation in every row, different rows differ, and positions are spread uniformly."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters._permutation_shuffle_cuda import shuffled_rows_tight


@pytest.mark.parametrize("n", [2, 3, 7, 64, 1000, 65536, 100000, 131073])
def test_every_row_is_a_permutation(n):
    """Odd, power-of-two and just-above-a-power sizes: each row holds every index exactly once."""
    idx = cp.arange(n, dtype=cp.int32)
    rows = cp.asnumpy(shuffled_rows_tight(cp, idx, 5, seed=11))
    for r in rows:
        assert np.array_equal(np.sort(r), np.arange(n))
    if n >= 64:
        assert len({r.tobytes() for r in rows}) == 5


def test_positions_are_spread_uniformly():
    """Over 400 rows of 1000 elements the image of position 0 covers the range without a strong bias (chi-square over 10 deciles)."""
    rows = cp.asnumpy(shuffled_rows_tight(cp, cp.arange(1000, dtype=cp.int32), 400, seed=3))
    counts = np.bincount(rows[:, 0] // 100, minlength=10)
    chi2 = float(((counts - 40.0) ** 2 / 40.0).sum())
    assert chi2 < 30.0  # 9 degrees of freedom: p < 1e-3 above 27.9
