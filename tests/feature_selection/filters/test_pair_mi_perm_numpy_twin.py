"""The NumPy twin of the permutation-batched pair MI kernel gives the compiled kernel's values (to float rounding), including the capped pairs and the block boundaries of the shuffles."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _pair_mi_perm_numpy_twin as twin
from mlframe.feature_selection.filters.info_theory import batch_pair_mi_perm_batched


def _case(seed: int, n: int, cols: int, bins: int, k_y: int, k: int):
    """Random integer codes, a target with a planted dependence on one column, and ``k`` shuffles of the target."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, bins, (n, cols)).astype(np.int8)
    y = rng.integers(0, k_y, n).astype(np.int64)
    y[: n // 3] = data[: n // 3, 0] % k_y  # signal: the MI is not all rounding noise
    nb = np.full(cols, bins, dtype=np.int64)
    ia, ib = (v.astype(np.int64) for v in np.triu_indices(cols, 1))
    perms = np.stack([y[rng.permutation(n)] for _ in range(k)])
    fy = np.bincount(y, minlength=k_y) / n
    return data, nb, ia, ib, perms, fy


@pytest.mark.parametrize("bins, k_y", [(4, 2), (16, 3), (32, 4)])
def test_twin_equals_the_kernel_body(bins, k_y):
    """Same ``(K, n_pairs)`` matrix as the kernel's Python body, to 1e-12 relative."""
    data, nb, ia, ib, perms, fy = _case(0, 600, 6, bins, k_y, 5)
    cap = 10_000_000
    want = batch_pair_mi_perm_batched.py_func(data, ia, ib, nb, perms, fy, cap)
    got = twin.batch_pair_mi_perm_numpy(data, ia, ib, nb, perms, fy, cap)
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-12, atol=1e-14)


def test_a_pair_over_the_cell_cap_scores_zero_like_the_kernel():
    """A table larger than ``cap`` cells is skipped (0 for every shuffle), the others are scored."""
    data, nb, ia, ib, perms, fy = _case(1, 400, 5, 8, 2, 4)
    cap = 8 * 8 * 2 - 1  # every pair is over the cap
    got = twin.batch_pair_mi_perm_numpy(data, ia, ib, nb, perms, fy, cap)
    assert not got.any()
    cap = 10_000_000
    assert np.allclose(got := twin.batch_pair_mi_perm_numpy(data, ia, ib, nb, perms, fy, cap), batch_pair_mi_perm_batched.py_func(data, ia, ib, nb, perms, fy, cap), rtol=1e-12, atol=1e-14) and got.any()


def test_shuffle_blocks_do_not_change_the_values(monkeypatch):
    """Processing the shuffles in blocks of one gives the matrix of one block."""
    data, nb, ia, ib, perms, fy = _case(2, 500, 5, 8, 3, 7)
    cap = 10_000_000
    one_block = twin.batch_pair_mi_perm_numpy(data, ia, ib, nb, perms, fy, cap)
    monkeypatch.setattr(twin, "_BLOCK_ELEMENTS", 500)  # one shuffle per block
    assert np.array_equal(twin.batch_pair_mi_perm_numpy(data, ia, ib, nb, perms, fy, cap), one_block)


def test_an_empty_frame_gives_zeros():
    """No rows: a zero matrix of the right shape, like the kernel."""
    data = np.empty((0, 3), dtype=np.int8)
    got = twin.batch_pair_mi_perm_numpy(data, np.array([0]), np.array([1]), np.array([2, 2, 2]), np.empty((4, 0), dtype=np.int64), np.array([0.5, 0.5]), 1000)
    assert got.shape == (4, 1) and not got.any()
