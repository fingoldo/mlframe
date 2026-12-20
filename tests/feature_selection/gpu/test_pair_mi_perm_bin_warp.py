"""The warp-transform kernel of the pair maxT floor (version 4, 32-bit counters) gives version 2's matrix to rounding for every permutations-a-pass, row tail, block width and class balance."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from mlframe.feature_selection.filters import _pair_mi_perm_cuda as P
from mlframe.feature_selection.filters import _pair_mi_perm_cuda_bin as B

pytestmark = pytest.mark.gpu


def _case(n: int, bins: "list[int]", n_pairs: int, k: int, p1: float, seed: int):
    """Byte codes of columns with the given bin counts, random pairs, ``k`` permutations of a binary target with ``p1`` ones, and its frequencies."""
    rng = np.random.default_rng(seed)
    nb = np.asarray(bins, dtype=np.int64)
    x = np.stack([rng.integers(0, b, n) for b in nb], axis=1).astype(np.uint8)
    a = rng.integers(0, len(bins), n_pairs).astype(np.int64)
    b = rng.integers(0, len(bins), n_pairs).astype(np.int64)
    y = (rng.random(n) < p1).astype(np.uint8)
    perms = np.stack([rng.permutation(y) for _ in range(k)])
    return x, a, b, nb, perms, np.bincount(y, minlength=2).astype(np.float64) / n


def _v2_v4(monkeypatch, args, ran=None):
    """``(version 2, version 4)`` matrices of one case on the 32-bit counters; ``ran`` collects the names of the launched kernels."""
    monkeypatch.setenv("MLFRAME_PAIR_PERM_COUNTERS16", "0")
    monkeypatch.setenv("MLFRAME_PAIR_PERM_LUT", "1")
    monkeypatch.setenv("MLFRAME_PAIR_PERM_WARP", "0")
    v2 = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    monkeypatch.setenv("MLFRAME_PAIR_PERM_WARP", "1")
    if ran is not None:
        real = B.block_size_for

        def spy(fn, *a, **k):
            """Record the kernel name, then size the block as production does."""
            ran.append(fn.name)
            return real(fn, *a, **k)

        monkeypatch.setattr(B, "block_size_for", spy)
    return v2, P.pair_mi_perm_matrix_cuda(*args, 10_000)


@pytest.mark.parametrize("bins", [[2, 2], [2, 5, 7], [5, 9, 12], [18, 18, 17], [30, 30, 18], [48, 40]])
@pytest.mark.parametrize("p1", [0.5, 0.08])
def test_every_permutations_a_pass_matches_version_2(monkeypatch, bins, p1):
    """Tables from 4 to 2304 cells take 8 down to 2 permutations a pass (the bits above the fifth in registers, a cell over 2 to 32 lanes); balanced and imbalanced targets alike."""
    args = _case(9_001, bins, 40, 25, p1, seed=len(bins) * 7 + int(p1 * 100))
    ran: list = []
    v2, v4 = _v2_v4(monkeypatch, args, ran)
    assert ran and set(ran) == {"pair_mi_perm_bin_warp"}
    assert np.abs(v2 - v4).max() < 1e-12
    assert np.abs(v4).max() > 0.0


@pytest.mark.parametrize("n", [1, 3, 15, 16, 17, 31, 4_003, 70_001])
@pytest.mark.parametrize("k", [1, 5, 7, 25])
def test_row_tails_and_short_last_pass_match_version_2(monkeypatch, n, k):
    """Row counts around the 16-row load and the word, and permutation counts that leave a short last pass: equal to rounding."""
    args = _case(n, [2, 6, 18], 30, k, 0.3, seed=n % 97 + k)
    v2, v4 = _v2_v4(monkeypatch, args)
    assert v4.shape == v2.shape == (k, 30)
    assert np.abs(v2 - v4).max() < 1e-12


@pytest.mark.parametrize("threads", [32, 96, 160, 1024])
def test_any_block_width_gives_the_same_matrix(monkeypatch, threads):
    """From one warp (fewer warps than permutations) to 32: the cells and permutations are split over the warps in a fixed way and the matrix is version 2's."""
    args = _case(5_003, [2, 12, 30], 30, 25, 0.4, seed=threads)
    monkeypatch.setenv("MLFRAME_PAIR_PERM_COUNTERS16", "0")
    monkeypatch.setenv("MLFRAME_PAIR_PERM_WARP", "0")
    v2 = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    monkeypatch.setenv("MLFRAME_PAIR_PERM_WARP", "1")
    monkeypatch.setattr(B, "block_size_for", lambda *a, **k: threads)
    v4 = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    assert np.abs(v2 - v4).max() < 1e-12


def test_version_4_is_repeatable_to_the_bit(monkeypatch):
    """The per-warp partial sums are added in a fixed order: two launches give the same bits."""
    args = _case(70_001, [18, 30, 7], 30, 25, 0.2, seed=5)
    monkeypatch.setenv("MLFRAME_PAIR_PERM_WARP", "1")
    first = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    assert np.array_equal(first, P.pair_mi_perm_matrix_cuda(*args, 10_000))


def test_a_constant_pair_holding_every_row_in_one_cell(monkeypatch):
    """Two constant columns put every row in one cell (one outcome per permutation pattern): the MI is zero as in version 2."""
    n = 70_001
    x = np.zeros((n, 2), dtype=np.uint8)
    rng = np.random.default_rng(3)
    y = (rng.random(n) < 0.1).astype(np.uint8)
    perms = np.stack([rng.permutation(y) for _ in range(9)])
    args = (x, np.array([0]), np.array([1]), np.array([2, 2], dtype=np.int64), perms, np.bincount(y, minlength=2).astype(np.float64) / n)
    v2, v4 = _v2_v4(monkeypatch, args)
    assert np.abs(v2 - v4).max() < 1e-12 and np.abs(v4).max() < 1e-12


def test_the_maxima_of_the_fit_route_match_version_2(monkeypatch):
    """``maxima_only`` with a per-pair bias (the route of the fit's floor) gives version 2's maxima."""
    x, a, b, nb, perms, fy = _case(70_001, [18, 18, 30, 5], 50, 25, 0.5, seed=9)
    bias = np.random.default_rng(1).random(a.shape[0]) * 1e-4
    out = {}
    for w in ("0", "1"):
        monkeypatch.setenv("MLFRAME_PAIR_PERM_WARP", w)
        out[w] = B.launch_pairs_binary(cp, x, a, b, nb, perms, fy, 10_000, maxima_only=True, pair_bias=bias)
    assert out["1"].shape == (25,)
    assert np.abs(out["0"] - out["1"]).max() < 1e-12


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 7, 8, 25])
def test_a_one_bin_operand_matches_version_2_for_every_permutations_a_pass(monkeypatch, k):
    """A one-bin b operand (a constant column) beside a spread a: the multiply-high reciprocal of nb_b = 1 wraps to 0, and the swizzle offset of its cells was c & SMASK
    instead of 0, so the class-1 counts were read from other outcomes (MI near 0.08 for an independent pair, version 2 near 1e-5). Every ordered pair of 1, 2, 5, 18 and 48
    bins, ``k`` permutations a pass from 1 to 8 and 25 (passes of 7)."""
    rng = np.random.default_rng(k)
    n, bins = 9_001, [1, 2, 5, 18, 48]
    x = np.stack([rng.integers(0, b, n) for b in bins], axis=1).astype(np.uint8)
    a, b = (v.ravel().astype(np.int64) for v in np.meshgrid(np.arange(len(bins)), np.arange(len(bins))))
    y = (rng.random(n) < 0.3).astype(np.uint8)
    perms = np.stack([rng.permutation(y) for _ in range(k)])
    args = (x, a, b, np.asarray(bins, dtype=np.int64), perms, np.bincount(y, minlength=2).astype(np.float64) / n)
    ran: list = []
    v2, v4 = _v2_v4(monkeypatch, args, ran)
    assert set(ran) == {"pair_mi_perm_bin_warp"}
    assert np.abs(v2 - v4).max() < 1e-12
