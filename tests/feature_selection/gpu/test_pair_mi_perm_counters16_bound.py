"""Above 65535 rows the pair floor takes the 16-bit counters for every pair whose smaller operand's largest bin holds at most 65535 rows (no half-word can carry), and 4-byte ones for the rest."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from mlframe.feature_selection.filters import _pair_mi_perm_cuda as P
from mlframe.feature_selection.filters import _pair_mi_perm_cuda_bin as B

pytestmark = pytest.mark.gpu


def _device_cols(x: np.ndarray):
    """The padded column-major device bytes the launch builds for the columns of ``x``."""
    return cp.asarray(B.gather_columns_cm(x, np.arange(x.shape[1]), pad_to=B.ROW_ALIGN))


@pytest.mark.parametrize("n", [1, 15, 16, 17, 4001, 100_003])
@pytest.mark.parametrize("hint", [1, 2, 3, 8, 9, 11, 12, 200])
def test_the_largest_bin_count_is_the_host_bincount_whatever_the_bin_hint(n, hint):
    """Every tier of the kernel (2, 8, 11 codes in registers, atomics only) counts every code: codes at or past the hint, a constant column, a column with one rare code of 200,
    row counts that leave padding in the last 16-byte load."""
    rng = np.random.default_rng(n + hint)
    spread = [rng.integers(0, hi, n) for hi in (2, 5, 9, 11, 40, 255)]
    x = np.stack([*spread, np.zeros(n, dtype=np.int64), np.where(np.arange(n) < 5, 200, 7)], axis=1).astype(np.uint8)
    got = B.column_max_counts(cp, _device_cols(x), n, cp.full(x.shape[1], hint, dtype=cp.int32))
    assert got.tolist() == [int(np.bincount(x[:, j]).max()) for j in range(x.shape[1])]


def test_the_pairs_that_take_the_16_bit_form():
    """Above the row limit a pair is narrow when its smaller operand's largest bin fits a half-word: two constant columns are not, a constant and a spread column are;
    below the limit every pair is; with the 16-bit form or the table form off none is."""
    rng = np.random.default_rng(3)
    n = 70_003
    x = np.stack([np.zeros(n), np.zeros(n), rng.integers(0, 5, n), rng.integers(0, 5, n)], axis=1).astype(np.uint8)
    d_nb = cp.asarray(np.array([1, 1, 5, 5], dtype=np.int32))
    a, b = np.array([0, 0, 2, 1]), np.array([1, 2, 3, 3])
    assert B.counters16_pairs(cp, _device_cols(x), d_nb, n, a, b).tolist() == [False, True, True, True]
    small = x[:60_000]
    assert B.counters16_pairs(cp, _device_cols(small), d_nb, 60_000, a, b).all()


@pytest.mark.parametrize("env", ["MLFRAME_PAIR_PERM_COUNTERS16", "MLFRAME_PAIR_PERM_LUT"])
def test_no_pair_is_narrow_with_a_form_switched_off(monkeypatch, env):
    """``MLFRAME_PAIR_PERM_COUNTERS16=0`` or ``MLFRAME_PAIR_PERM_LUT=0`` keeps every pair on 4-byte counters, below the row limit too."""
    monkeypatch.setenv(env, "0")
    x = np.zeros((100, 2), dtype=np.uint8)
    assert not B.counters16_pairs(cp, _device_cols(x), cp.asarray(np.array([2, 2], dtype=np.int32)), 100, np.array([0]), np.array([1])).any()


def _case(n: int, seed: int):
    """Spread columns of 2 to 48 bins, two constant columns (a cell of every row), the pairs among them, 25 permutations of a binary target."""
    rng = np.random.default_rng(seed)
    bins = [2, 5, 12, 32, 48, 1, 1]
    x = np.stack([rng.integers(0, b, n) for b in bins], axis=1).astype(np.uint8)
    x[: n // 3, 1] = 0  # a skewed column: its largest bin is a third of the rows
    ii, jj = np.triu_indices(len(bins), 1)
    y = (rng.random(n) < 0.3).astype(np.uint8)
    perms = np.stack([rng.permutation(y) for _ in range(25)])
    return x, ii.astype(np.int64), jj.astype(np.int64), np.asarray(bins, dtype=np.int64), perms, np.bincount(y, minlength=2).astype(np.float64) / n


@pytest.mark.parametrize("seed", [41, 42])
def test_above_the_row_limit_the_mixed_launch_gives_the_32_bit_matrix_and_runs_the_16_bit_kernel(monkeypatch, seed):
    """70003 rows: the narrow pairs go through the 16-bit kernel (it is launched), the pair of the two constant columns keeps 4-byte counters, and the matrix equals the all
    4-byte one to rounding."""
    args = _case(70_003, seed)
    monkeypatch.setenv("MLFRAME_PAIR_PERM_COUNTERS16", "0")
    wide = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    monkeypatch.setenv("MLFRAME_PAIR_PERM_COUNTERS16", "1")
    launched = []
    real = B._kernel_lut16s
    monkeypatch.setattr(B, "_kernel_lut16s", lambda cp_: launched.append(1) or real(cp_))
    mixed = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    assert launched, "the 16-bit kernel never ran above the row limit"
    assert np.abs(wide - mixed).max() < 1e-12


def test_the_bound_is_what_keeps_a_full_cell_off_the_16_bit_form(monkeypatch):
    """Forcing the two constant columns (one cell of 70003 rows) onto the 16-bit form carries out of the half-word and changes the MI: the bound is load-bearing."""
    n = 70_003
    rng = np.random.default_rng(5)
    x = np.zeros((n, 2), dtype=np.uint8)
    y = (rng.random(n) < 0.3).astype(np.uint8)
    perms = np.stack([rng.permutation(y) for _ in range(9)])
    args = (x, np.array([0]), np.array([1]), np.array([1, 1], dtype=np.int64), perms, np.bincount(y, minlength=2).astype(np.float64) / n)
    honest = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    monkeypatch.setattr(B, "counters16_pairs", lambda cp_, d_cols, d_nb, n_, a, b: np.ones(a.shape[0], dtype=bool))
    forced = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    assert np.abs(honest).max() < 1e-12
    assert np.abs(forced - honest).max() > 1e-6


@pytest.mark.parametrize("p1", [0.5, 0.1, 0.02])
@pytest.mark.parametrize("n, k", [(17, 25), (4_001, 1), (4_001, 7), (30_001, 25), (70_003, 9)])
def test_the_swizzled_16_bit_form_gives_version_3_and_the_general_matrix(monkeypatch, p1, n, k):
    """Version 5 (the outcome word XOR the low bits of the cell index) against version 3 and the general kernel: balanced and imbalanced targets, row tails, 1 to 8
    permutations a pass and a short last pass, below and above the row limit; version 5 is the one launched."""
    rng = np.random.default_rng(int(p1 * 100) + n + k)
    bins = [1, 2, 5, 12, 18, 32, 48]
    x = np.stack([rng.integers(0, b, n) for b in bins], axis=1).astype(np.uint8)
    a, b = (v.ravel().astype(np.int64) for v in np.meshgrid(np.arange(len(bins)), np.arange(len(bins))))
    y = (rng.random(n) < p1).astype(np.uint8)
    perms = np.stack([rng.permutation(y) for _ in range(k)])
    args = (x, a, b, np.asarray(bins, dtype=np.int64), perms, np.bincount(y, minlength=2).astype(np.float64) / n)
    monkeypatch.setenv("MLFRAME_PAIR_PERM_BIN", "0")
    general = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    monkeypatch.setenv("MLFRAME_PAIR_PERM_BIN", "1")
    monkeypatch.setenv("MLFRAME_PAIR_PERM_LUT16_SWIZZLE", "0")
    v3 = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    monkeypatch.setenv("MLFRAME_PAIR_PERM_LUT16_SWIZZLE", "1")
    launched = []
    real = B._kernel_lut16s
    monkeypatch.setattr(B, "_kernel_lut16s", lambda cp_: launched.append(1) or real(cp_))
    v5 = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    assert launched
    assert np.abs(v5 - v3).max() < 1e-12
    assert np.abs(v5 - general).max() < 1e-12
