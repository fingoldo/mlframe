"""The pair maxT floor takes the smallest permutations-a-pass with the fewest passes, and the warp kernel built for 6, 7 and 8 permutations a pass still matches version 2."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _pair_mi_perm_cuda_bin as B


@pytest.mark.parametrize(
    ("kb_max", "k", "want"),
    [(6, 25, 5), (5, 25, 5), (8, 25, 7), (7, 25, 7), (4, 25, 4), (6, 12, 6), (8, 24, 8), (8, 1, 1), (3, 2, 2), (0, 25, 0)],
)
def test_balanced_keeps_the_pass_count_with_the_smallest_width(kb_max, k, want):
    """``ceil(k / ceil(k / kb_max))``: the passes of the widest fit, each as narrow as they can be; 0 (nothing fits) stays 0."""
    got = B.balanced_perms_per_pass(kb_max, k)
    assert got == want
    if want:
        assert -(-k // got) == -(-k // kb_max)


def test_balanced_on_an_array_matches_the_scalar():
    """The array form gives the scalar answer per element."""
    kb = np.array([6, 5, 8, 0, 1], dtype=np.int64)
    got = B.balanced_perms_per_pass(kb, 25)
    assert got.tolist() == [B.balanced_perms_per_pass(int(v), 25) for v in kb]


cp = pytest.importorskip("cupy")
from mlframe.feature_selection.filters import _pair_mi_perm_cuda as P


def _case(n: int, bins: "list[int]", n_pairs: int, k: int, seed: int):
    """Byte codes of columns with the given bin counts, random pairs, ``k`` permutations of a binary target, and its frequencies."""
    rng = np.random.default_rng(seed)
    nb = np.asarray(bins, dtype=np.int64)
    x = np.stack([rng.integers(0, b, n) for b in nb], axis=1).astype(np.uint8)
    a = rng.integers(0, len(bins), n_pairs).astype(np.int64)
    b = rng.integers(0, len(bins), n_pairs).astype(np.int64)
    y = (rng.random(n) < 0.3).astype(np.uint8)
    perms = np.stack([rng.permutation(y) for _ in range(k)])
    return x, a, b, nb, perms, np.bincount(y, minlength=2).astype(np.float64) / n


@pytest.mark.gpu
@pytest.mark.parametrize(("bins", "k", "kb"), [([12, 12], 25, 5), ([12, 12], 12, 6), ([8, 8], 21, 7), ([2, 2], 24, 8)])
def test_launch_builds_the_balanced_width_and_matches_version_2(monkeypatch, bins, k, kb):
    """A 12 x 12 table with 25 permutations runs passes of 5 (the widest fit is 6); 6, 7 and 8 a pass are reached through other permutation counts and match version 2 to rounding."""
    args = _case(9_001, bins, 40, k, seed=k)
    monkeypatch.setenv("MLFRAME_PAIR_PERM_COUNTERS16", "0")
    monkeypatch.setenv("MLFRAME_PAIR_PERM_LUT", "1")
    monkeypatch.setenv("MLFRAME_PAIR_PERM_WARP", "0")
    v2 = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    monkeypatch.setenv("MLFRAME_PAIR_PERM_WARP", "1")
    built: list = []
    real = B._kernel_warp

    def spy(cp_, width):
        """Record the permutations a pass the launcher asks for, then build as production does."""
        built.append(int(width))
        return real(cp_, width)

    monkeypatch.setattr(B, "_kernel_warp", spy)
    v4 = P.pair_mi_perm_matrix_cuda(*args, 10_000)
    assert built and set(built) == {kb}
    assert np.abs(v2 - v4).max() < 1e-12
    assert np.abs(v4).max() > 0.0
